"""B5: matched attack comparison under consistent perturbation constraints.

For one protocol (argv[1]), against the re-derived full-feature model-0
checkpoint, measures every attack with a consistent set of columns:
access type, mean and max L-infinity, mean L2, queries used, raw ASR and
conditional ASR.

Then adds the matched variants the review asked for:
  - rl_ppo_eps0.1 / rl_dqn_eps0.1: the RL attacks with their CUMULATIVE
    L-infinity deviation clipped to the same 0.1 bound FGSM and PGD use.
    Note that IDSGym's `perturbation_budget=0.1` is a PER-STEP action bound
    with max_steps=100, which is why unclipped PPO measures L-inf ~0.48 and
    is not comparable to FGSM/PGD at eps=0.1.
  - fgsm_at_ppo_linf / pgd_at_ppo_linf: FGSM and PGD re-run at eps set to
    PPO's measured mean L-infinity on this protocol, so the gradient attacks
    are given the same perturbation magnitude the RL attacker actually used.

Reuses QueryCountingModel and QUERY_COUNTABLE from scripts/run_attack_suite.py
rather than reimplementing query accounting.

Seeds: deterministic attacks (FGSM, PGD, JSMA) run once. Stochastic attacks
(ZOO, NES, PPO, DQN) run with attack seeds 0-4, against the single fixed
target checkpoint, so the spread is attack randomness only.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.review2_common import (  # noqa: E402
    OUT, N_SAMPLES, SEEDS, attack_sample, conditional_asr, load_fullfeature,
    quiet, set_all_seeds, write_csv,
)
from scripts.run_attack_suite import QueryCountingModel  # noqa: E402

ACCESS = {
    "fgsm": "white-box (gradients)", "pgd": "white-box (gradients)",
    "jsma": "white-box (gradients)", "zoo": "black-box (score queries)",
    "nes": "black-box (score queries)", "rl_ppo": "black-box (score queries, learned)",
    "rl_dqn": "black-box (score queries, learned)",
}
PPO_STEPS = 150_000
DQN_STEPS = 50_000
TARGET_MODEL_SEED = 0


def eps_bounded_constraints(base_constraints_cls, mask, eps: float, env_holder: dict):
    """A FeatureConstraints whose apply() additionally enforces a CUMULATIVE
    L-infinity cap relative to the episode's original flow.

    Bounding the constraint object rather than overriding IDSGym.step() is
    deliberate: the committed step() queries the model, computes the reward and
    decides termination all from whatever apply() returns, so capping here
    keeps the reward the agent learns from consistent with the state it is
    actually in. Capping after step() would train the agent on a reward for a
    state it was never left in. The committed gym and constraint classes are
    not modified.
    """
    class EpsBoundedConstraints(base_constraints_cls):
        def apply(self, x_orig, delta):
            out = super().apply(x_orig, delta)          # committed mask + clip + restore
            env = env_holder.get("env")
            o = getattr(env, "_original_obs", None) if env is not None else None
            if o is None:
                return out
            lo = np.clip(o - eps, 0.0, 1.0)
            hi = np.clip(o + eps, 0.0, 1.0)
            out = np.clip(out, lo, hi)
            # re-assert the project's invariant: immutable features never move
            return np.where(self.mask, out, x_orig)

    return EpsBoundedConstraints(mask=mask, x_min=0.0, x_max=1.0)


def perturbation_stats(X, X_adv) -> dict:
    d = np.abs(X_adv - X)
    linf_per_sample = d.max(axis=1)
    l2_per_sample = np.linalg.norm(X_adv - X, axis=1)
    return {
        "linf_mean": float(linf_per_sample.mean()),
        "linf_max": float(linf_per_sample.max()),
        "l2_mean": float(l2_per_sample.mean()),
        "l2_max": float(l2_per_sample.max()),
        "n_features_touched_mean": float((d > 1e-9).sum(axis=1).mean()),
    }


def main() -> int:
    split = sys.argv[1]
    import torch
    torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 3)

    from adversim.data.nslkdd import NSLKDDDataset
    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.gym_env.ids_gym import IDSGym
    from adversim.attacks.fgsm import FGSMAttack
    from adversim.attacks.pgd import PGDAttack
    from adversim.attacks.jsma import JSMAAttack
    from adversim.attacks.zoo import ZOOAttack
    from adversim.attacks.nes import NESAttack
    from adversim.attacks.rl_agent import RLAttack

    ds = NSLKDDDataset(split=split)
    ds.load_and_preprocess()
    X_attack = attack_sample(ds.X_test, ds.y_test, N_SAMPLES)
    constraints = FeatureConstraints(mask=ds.feature_mask)
    model = load_fullfeature(split, TARGET_MODEL_SEED, ds.n_features)
    print(f"[{split}] target = re-derived fullfeature seed {TARGET_MODEL_SEED}, "
          f"{len(X_attack)} attack flows", flush=True)

    rows = []

    def record(attack, seed, X_adv, elapsed, n_queries, variant, note):
        raw, cond, det = conditional_asr(model, X_attack, X_adv)
        st = perturbation_stats(X_attack, X_adv)
        rows.append({
            "protocol": split, "attack": attack, "variant": variant,
            "access_type": ACCESS.get(attack.split("_at_")[0].replace("_eps0.1", ""), "?"),
            "attack_seed": seed, "asr_raw": raw, "asr_conditional": cond,
            "n": len(X_attack), "n_detected_pre_attack": det,
            **st,
            "queries_total": n_queries if n_queries is not None else "",
            "queries_per_sample": (round(n_queries / len(X_attack), 2)
                                   if n_queries is not None else ""),
            "secs": round(elapsed, 1), "note": note,
        })
        print(f"  [{split}] {attack:18s} seed={seed} raw={raw:.4f} cond={cond:.4f} "
              f"linf_mean={st['linf_mean']:.4f} linf_max={st['linf_max']:.4f} "
              f"({elapsed:.0f}s)", flush=True)
        write_csv(rows, f"b5_matched_{split}.csv")   # checkpoint every attack

    # ---------- deterministic white-box, standard config ----------
    for name, mk in [("fgsm", lambda: FGSMAttack(model, constraints, eps=0.1)),
                     ("pgd", lambda: PGDAttack(model, constraints, eps=0.1,
                                               eps_step=0.01, max_iter=100)),
                     ("jsma", lambda: JSMAAttack(model, constraints, theta=0.1, gamma=1.0))]:
        t0 = time.time()
        with quiet():
            X_adv = mk().generate(X_attack)
        record(name, "det", X_adv, time.time() - t0, None, "standard",
               "deterministic given a fixed model and sample set")

    # ---------- stochastic black-box, standard config ----------
    for seed in SEEDS:
        t0 = time.time()
        set_all_seeds(seed)
        with quiet():
            X_adv = ZOOAttack(model, constraints, max_iter=50, nb_parallel=1).generate(X_attack)
        record("zoo", seed, X_adv, time.time() - t0, None, "standard",
               "ART builds its own estimator, so queries are not countable here")

    for seed in SEEDS:
        t0 = time.time()
        set_all_seeds(seed)
        counter = QueryCountingModel(model)
        with quiet():
            X_adv = NESAttack(counter, constraints, sigma=0.01, iterations=200).generate(X_attack)
        record("nes", seed, X_adv, time.time() - t0, counter.n_queries, "standard", "")

    # ---------- RL, standard config and eps-clipped variant ----------
    for algo, steps in [("ppo", PPO_STEPS), ("dqn", DQN_STEPS)]:
        for variant, eps_clip in [("standard", None), ("eps0.1 cumulative clip", 0.1)]:
            for seed in SEEDS:
                t0 = time.time()
                set_all_seeds(seed)
                counter = QueryCountingModel(model)
                atk = RLAttack(counter, constraints, ds, algorithm=algo,
                               total_timesteps=steps, n_bins=5)
                if eps_clip is not None:
                    holder = {"env": atk.env}
                    atk.env.constraints = eps_bounded_constraints(
                        FeatureConstraints, ds.feature_mask, eps_clip, holder)
                with quiet():
                    atk.train(seed=seed)
                    X_adv = atk.generate(X_attack)
                label = f"rl_{algo}" + ("" if eps_clip is None else "_eps0.1")
                record(label, seed, X_adv, time.time() - t0, counter.n_queries, variant,
                       f"{steps} timesteps" + ("" if eps_clip is None
                                               else "; cumulative L-inf capped at 0.1"))
                write_csv(rows, f"b5_matched_{split}.csv")   # checkpoint as we go

    # ---------- FGSM / PGD at PPO's measured mean L-infinity ----------
    ppo_linf = float(np.mean([r["linf_mean"] for r in rows
                              if r["attack"] == "rl_ppo" and r["variant"] == "standard"]))
    print(f"[{split}] PPO measured mean L-inf = {ppo_linf:.6f}; "
          f"re-running FGSM/PGD at that eps", flush=True)
    for name, mk in [("fgsm_at_ppo_linf",
                      lambda: FGSMAttack(model, constraints, eps=ppo_linf)),
                     ("pgd_at_ppo_linf",
                      lambda: PGDAttack(model, constraints, eps=ppo_linf,
                                        eps_step=ppo_linf / 10, max_iter=100))]:
        t0 = time.time()
        with quiet():
            X_adv = mk().generate(X_attack)
        record(name, "det", X_adv, time.time() - t0, None,
               f"eps matched to PPO mean L-inf = {ppo_linf:.4f}", "")

    write_csv(rows, f"b5_matched_{split}.csv")
    print(f"[{split}] B5 done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
