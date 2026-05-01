"""Run the existing attack suite under one dataset/protocol combination.

Same attacks, same hyperparameters and same sample counts as the original
rerun_seeds.py -- only the dataset/protocol changes, so old and new numbers are
directly comparable. Deterministic attacks (FGSM, PGD, JSMA) run once and are
recorded with seed="det"; stochastic ones (ZOO, NES, PPO, DQN) run over N seeds
with the RL agents retrained per seed.

The target IDS is FIXED (the seed-0 checkpoint from run_baselines.py) so the
reported spread reflects attack randomness, not model randomness.

A "no_attack" control cell is also recorded: a zero perturbation pushed through
constraints.apply. Its ASR is the floor every real attack must be read against
-- it captures both the [0,1] clip acting on test features that the
train-fitted scaler mapped outside the unit range and, far more importantly on
KDDTest+, the attacks the IDS already fails to detect before anything is
perturbed. Reading ASR without it overstates what the attack accomplished.

Every cell is appended immediately and completed cells are skipped on rerun,
so this can be stopped and resumed freely.

Usage:
    python scripts/run_attack_suite.py --dataset nsl-kdd --split random
    python scripts/run_attack_suite.py --dataset nsl-kdd --split official
"""

import argparse
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Attacks whose queries this script can actually count. FGSM/PGD/JSMA/ZOO
# build an ART estimator via ids_model.get_art_classifier() at construction
# time, and ART calls the raw underlying model directly -- a Python-level
# wrapper around predict()/predict_proba() never sees those calls. NES and
# the RL attacks call ids_model.predict()/predict_proba() themselves, with no
# ART indirection, so counting there is exact. Query totals are only ever
# reported for members of this set; every other attack's queries_* columns
# stay blank rather than silently reporting zero.
QUERY_COUNTABLE = {"nes", "rl_ppo", "rl_dqn"}


class QueryCountingModel:
    """Wraps an IDSModel, counting every row scored via predict/predict_proba.

    One "query" = one row submitted to predict or predict_proba -- the same
    definition scripts/measure_queries.py uses for its MLP forward-hook count,
    so totals from this wrapper are comparable to that script's numbers.
    Counting at the predict/predict_proba boundary means no attack
    implementation needs to change: every QUERY_COUNTABLE attack calls one or
    both of these on whatever model object it is given.
    """

    def __init__(self, inner):
        self._inner = inner
        self.n_queries = 0

    def predict(self, X):
        self.n_queries += len(X)
        return self._inner.predict(X)

    def predict_proba(self, X):
        self.n_queries += len(X)
        return self._inner.predict_proba(X)

    def __getattr__(self, item):
        return getattr(self._inner, item)


# Which attacks apply to which target. RF has no usable gradients, so the
# white-box attacks are MLP-only -- this mirrors the original suite exactly.
PLAN = {
    "mlp": {
        "deterministic": ["no_attack", "fgsm", "pgd", "jsma"],
        "stochastic": ["nes", "zoo", "rl_ppo", "rl_dqn"],
    },
    "rf": {
        "deterministic": ["no_attack"],
        "stochastic": ["nes", "zoo", "rl_dqn", "rl_ppo"],
    },
}


def set_all_seeds(s: int) -> None:
    import torch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="nsl-kdd",
                    choices=["nsl-kdd", "cicids2017", "cicids2017-corrected"])
    ap.add_argument("--split", default="random", choices=["random", "official"])
    ap.add_argument("--targets", default="mlp,rf")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-list", default="")
    ap.add_argument("--attacks", default="",
                    help="comma list restricting which attacks run")
    ap.add_argument("--n-samples-mlp", type=int, default=1000)
    ap.add_argument("--n-samples-rf", type=int, default=300)
    ap.add_argument("--rl-steps-ppo", type=int, default=150_000)
    ap.add_argument("--rl-steps-dqn", type=int, default=50_000)
    ap.add_argument("--target-seed", type=int, default=0,
                    help="which trained checkpoint is attacked")
    ap.add_argument("--out", default="results/asr_seeds.csv")
    ap.add_argument("--persist", default=True,
                    action=argparse.BooleanOptionalAction,
                    help="write per-sample arrays + meta.json for every cell "
                         "(default on; see adversim/evaluation/persistence.py)")
    ap.add_argument("--per-sample-root", default="results/per_sample")
    ap.add_argument("--assert-eps-bound", action=argparse.BooleanOptionalAction,
                     default=True,
                     help="for fgsm/pgd, hard-fail the cell if any mutable-"
                          "feature perturbation exceeds eps+1e-6 (runtime check)")
    args = ap.parse_args()

    seeds = ([int(s) for s in args.seed_list.split(",")]
             if args.seed_list else list(range(args.seeds)))
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    restrict = {a for a in args.attacks.split(",") if a}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def log(m):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {m}", flush=True)

    # ---- resume: what is already recorded? ----
    done: set[tuple] = set()
    if out.exists():
        # converters= keeps attack names as literal strings; without it pandas
        # would read a control cell named e.g. "none"/"null" as NaN and the
        # cell would silently never count as done.
        prev = pd.read_csv(out, converters={"attack": str, "seed": str})
        ok = prev[prev["status"] == "ok"] if "status" in prev.columns else prev
        done = {
            (r.dataset, r.split, r.target, r.attack, r.seed)
            for r in ok.itertuples()
        }
        log(f"resume: {len(done)} cells already recorded in {out}")

    from adversim.data.registry import build_dataset, model_path
    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.evaluation.metrics import attack_success_rate, perturbation_distance
    from adversim.evaluation import persistence
    from adversim.models.mlp import MLPIDS
    from adversim.models.random_forest import RandomForestIDS

    log(f"Loading {args.dataset} (split={args.split}) ...")
    ds = build_dataset(args.dataset, args.split)
    ds.load_and_preprocess()
    mask = ds.feature_mask
    mutable_idx = np.where(mask)[0]
    mutable_names = [ds.feature_names[i] for i in mutable_idx]
    constraints = FeatureConstraints(mask=mask)
    log(f"features={ds.n_features} mutable={ds.n_mutable}")

    # Both checkpoints are loaded when available -- the one not being attacked
    # is still needed to score transferability. A missing checkpoint only
    # disables the transfer column, it does not stop the run.
    models = {}
    for name in ("mlp", "rf"):
        p = model_path(args.dataset, args.split, name, seed=args.target_seed)
        try:
            if name == "mlp":
                m = MLPIDS(n_features=ds.n_features)
                m.load(p)
            else:
                m = RandomForestIDS()
                m.load(p)
                m.model.n_jobs = 1  # single-row queries are ~3x faster
            models[name] = m
        except Exception as e:
            if name in targets:
                raise RuntimeError(f"cannot load target checkpoint {p}: {e}")
            log(f"note: {name} checkpoint unavailable ({p}); "
                "transferability against it will be blank")

    # Fixed attack-sample sets, drawn identically across seeds and protocols.
    X_all = ds.X_test[ds.y_test == 1]
    samples = {}
    for t in targets:
        n = min(args.n_samples_mlp if t == "mlp" else args.n_samples_rf, len(X_all))
        idx = np.random.RandomState(42).choice(len(X_all), n, replace=False)
        samples[t] = X_all[idx].astype(np.float32)
        det = models[t].predict(samples[t]).mean()
        log(f"{t}: {n} attack samples, pre-attack detection rate {det:.2%}")

    from adversim.attacks.fgsm import FGSMAttack
    from adversim.attacks.pgd import PGDAttack
    from adversim.attacks.jsma import JSMAAttack
    from adversim.attacks.zoo import ZOOAttack
    from adversim.attacks.nes import NESAttack
    from adversim.attacks.rl_agent import RLAttack

    ATTACK_PARAMS = {
        "no_attack": {},
        "fgsm": {"eps": 0.1},
        "pgd": {"eps": 0.1, "eps_step": 0.01, "max_iter": 100},
        "jsma": {"theta": 0.1, "gamma": 1.0},
        "zoo": {"max_iter": 50, "nb_parallel": 1},
        "nes": {"iterations": 200, "sigma": 0.01},
        "rl_ppo": {"total_timesteps": args.rl_steps_ppo},
        "rl_dqn": {"total_timesteps": args.rl_steps_dqn},
    }

    def run_cell(attack_name, seed, model, X):
        set_all_seeds(seed)
        if attack_name == "no_attack":
            # Control: no perturbation, only the constraint clip.
            return constraints.apply(X, np.zeros_like(X)), None

        # Query counting only wraps the model for attacks where the wrapper
        # actually sees every call (see QUERY_COUNTABLE above); other attacks
        # get the real model unwrapped, exactly as before.
        counter = QueryCountingModel(model) if attack_name in QUERY_COUNTABLE else None
        attacked_model = counter if counter is not None else model

        if attack_name == "fgsm":
            atk = FGSMAttack(attacked_model, constraints, eps=0.1)
        elif attack_name == "pgd":
            atk = PGDAttack(attacked_model, constraints, eps=0.1, max_iter=100)
        elif attack_name == "jsma":
            atk = JSMAAttack(attacked_model, constraints, theta=0.1, gamma=1.0)
        elif attack_name == "zoo":
            atk = ZOOAttack(attacked_model, constraints, max_iter=50, nb_parallel=1)
        elif attack_name == "nes":
            atk = NESAttack(attacked_model, constraints, iterations=200, sigma=0.01)
        elif attack_name in ("rl_ppo", "rl_dqn"):
            algo = "ppo" if attack_name == "rl_ppo" else "dqn"
            steps = args.rl_steps_ppo if algo == "ppo" else args.rl_steps_dqn
            atk = RLAttack(attacked_model, constraints, dataset=ds, algorithm=algo,
                           total_timesteps=steps)
            atk.train(total_timesteps=steps, seed=seed)
        else:
            raise ValueError(attack_name)
        X_adv = atk.generate(X)

        if args.assert_eps_bound and attack_name in ("fgsm", "pgd"):
            eps = ATTACK_PARAMS[attack_name]["eps"]
            delta = X_adv - X
            max_abs = float(np.max(np.abs(delta)))
            if max_abs > eps + 1e-6:
                raise RuntimeError(
                    f"epsilon bound violated: max|delta|={max_abs:.6f} > "
                    f"eps+1e-6={eps + 1e-6:.6f} (runtime check)"
                )
            immutable_delta = np.abs(delta)[:, ~mask]
            if immutable_delta.max() > 1e-9:
                bad = np.where(np.any(immutable_delta > 1e-9, axis=0))[0]
                raise RuntimeError(
                    f"mutable-set containment violated: non-zero delta on "
                    f"immutable feature indices {bad.tolist()} "
                    f"(runtime check)"
                )

        return X_adv, (counter.n_queries if counter is not None else None)

    def record(target, attack, seed, X, X_adv, model, elapsed, n_queries=None,
               extra=None):
        asr = attack_success_rate(model, X_adv)

        # Raw ASR counts every sample the model calls benign, including the
        # ones it was already missing before any perturbation. On KDDTest+
        # that pre-existing blind spot is large, so raw ASR credits the attack
        # for the IDS's own failure. asr_conditional fixes the denominator to
        # the samples the model actually detected first -- the fraction of a
        # working detector's correct calls that the perturbation overturns.
        pre = model.predict(X)
        post = model.predict(X_adv)
        detected = pre == 1
        n_detected = int(detected.sum())
        asr_cond = (float(np.mean(post[detected] == 0))
                    if n_detected else float("nan"))

        # queries per successful evasion, matching scripts/measure_queries.py's
        # definition: total queries spent generating this cell's adversarial
        # batch, divided by how many of those samples actually evaded (raw
        # ASR's numerator). n/a for a zero-evasion cell (undefined, not zero)
        # and blank for attacks outside QUERY_COUNTABLE.
        n_success = int(round(asr * len(X)))
        if n_queries is None:
            queries_total = queries_per_sample = queries_per_success = ""
        else:
            queries_total = n_queries
            queries_per_sample = round(n_queries / len(X), 2)
            queries_per_success = (round(n_queries / n_success, 2)
                                    if n_success else "n/a (0 evasions)")

        other = "rf" if target == "mlp" else "mlp"
        row = {
            "dataset": args.dataset, "split": args.split,
            "target": target, "attack": attack, "seed": seed,
            "asr": round(asr, 6),
            "asr_conditional": round(asr_cond, 6),
            "n_detected_pre_attack": n_detected,
            "pre_attack_detection_rate": round(float(detected.mean()), 6),
            "l2": round(perturbation_distance(X, X_adv, norm="l2"), 6),
            "linf": round(perturbation_distance(X, X_adv, norm="linf"), 6),
            "n": len(X),
            "n_success": n_success,
            "queries_total": queries_total,
            "queries_per_sample": queries_per_sample,
            "queries_per_success": queries_per_success,
            "rl_steps": (args.rl_steps_ppo if attack == "rl_ppo"
                         else args.rl_steps_dqn if attack == "rl_dqn" else ""),
            "transfer_to": other if other in models else "",
            "transfer_asr": (round(attack_success_rate(models[other], X_adv), 6)
                             if other in models else ""),
            "secs": round(elapsed, 1),
            "status": "ok",
        }
        row.update(extra or {})
        pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
        q_str = f" q/succ={queries_per_success}" if n_queries is not None else ""

        if args.persist:
            proba_clean = model.predict_proba(X)
            proba_adv = model.predict_proba(X_adv)
            persistence.save_cell(
                root=args.per_sample_root,
                dataset=args.dataset, split=args.split, model_name=target,
                attack=attack, seed=seed,
                X_clean=X, X_adv=X_adv, y_true=np.ones(len(X), dtype=np.int32),
                pred_clean=pre, pred_adv=post,
                proba_clean=proba_clean, proba_adv=proba_adv,
                mutable_feature_names=mutable_names,
                attack_params=ATTACK_PARAMS.get(attack, {}),
                extra_meta={
                    "asr": round(asr, 6), "asr_conditional": round(asr_cond, 6),
                    "n_queries": n_queries, "elapsed_secs": round(elapsed, 1),
                },
            )

        log(f"DONE {args.dataset}/{args.split}/{target}/{attack} seed={seed}  "
            f"ASR={asr:.2%} cond={asr_cond:.2%} L2={row['l2']:.4f}{q_str} "
            f"({elapsed:.0f}s)")

    def fail(target, attack, seed, err):
        pd.DataFrame([{
            "dataset": args.dataset, "split": args.split, "target": target,
            "attack": attack, "seed": seed, "status": f"FAILED: {err}",
        }]).to_csv(out, mode="a", header=not out.exists(), index=False)
        log(f"FAIL {args.dataset}/{args.split}/{target}/{attack} seed={seed}: {err}")

    for target in targets:
        model = models[target]
        X = samples[target]

        for attack in PLAN[target]["deterministic"]:
            if restrict and attack not in restrict:
                continue
            key = (args.dataset, args.split, target, attack, "det")
            if key in done:
                log(f"skip (done) {target}/{attack} [det]")
                continue
            t0 = time.time()
            try:
                X_adv, n_q = run_cell(attack, 0, model, X)
                record(target, attack, "det", X, X_adv, model, time.time() - t0,
                       n_queries=n_q)
            except Exception as e:
                fail(target, attack, "det", e)

        for attack in PLAN[target]["stochastic"]:
            if restrict and attack not in restrict:
                continue
            for seed in seeds:
                key = (args.dataset, args.split, target, attack, str(seed))
                if key in done:
                    log(f"skip (done) {target}/{attack} seed={seed}")
                    continue
                t0 = time.time()
                try:
                    X_adv, n_q = run_cell(attack, seed, model, X)
                    record(target, attack, seed, X, X_adv, model, time.time() - t0,
                           n_queries=n_q)
                except Exception as e:
                    fail(target, attack, seed, e)

    if args.persist:
        footprint = persistence.directory_footprint_bytes(args.per_sample_root)
        log(f"per-sample footprint so far: {args.per_sample_root} = "
            f"{footprint / 1e6:.1f} MB total")

    log("attack suite done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
