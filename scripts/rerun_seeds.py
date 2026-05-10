"""Multi-seed rerun of stochastic attacks on NSL-KDD for mean +/- SD reporting.

Deterministic attacks (FGSM, PGD, JSMA) are run once. Stochastic attacks
(ZOO, NES, PPO, DQN) are run over N seeds; RL agents are retrained per seed
so the reported SD reflects genuine training variance.

The target IDS models (mlp_nslkdd.pt, rf_nslkdd.pkl) are FIXED across seeds --
only the attack randomness varies, so variance is attributable to the attack.

Results are appended incrementally to results/seeds/ so a partial run is still
usable (each attack cell completes all its seeds before the next cell starts).

Usage:
    python scripts/rerun_seeds.py --seeds 5 --targets mlp,rf --n-samples 1000
"""

import argparse
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


def set_all_seeds(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    import torch
    torch.manual_seed(s)


def feature_weights(X, X_adv, mutable_idx, mutable_names):
    """Mean |delta| per mutable feature, plus normalized mass fraction.

    Returns list of dicts sorted by fraction desc (top features first).
    """
    diff = np.abs(X_adv - X)
    mean_change = diff.mean(axis=0)                      # (n_features,)
    mut = mean_change[mutable_idx]                       # (n_mutable,)
    total = float(mut.sum())
    frac = mut / total if total > 0 else np.zeros_like(mut)
    order = np.argsort(mut)[::-1]
    return [
        {
            "feature": mutable_names[k],
            "mean_abs_delta": round(float(mut[k]), 5),
            "mass_fraction": round(float(frac[k]), 5),
        }
        for k in order
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--targets", type=str, default="mlp,rf")
    ap.add_argument("--n-samples", type=int, default=1000)
    ap.add_argument("--outdir", type=str, default="results/seeds")
    ap.add_argument("--rl-steps-ppo", type=int, default=150_000)
    ap.add_argument("--rl-steps-dqn", type=int, default=50_000)
    ap.add_argument("--attacks", type=str, default="",
                    help="comma list to restrict stochastic attacks (smoke test)")
    ap.add_argument("--seed-list", type=str, default="",
                    help="explicit comma list of seeds (overrides --seeds; used to resume)")
    args = ap.parse_args()

    seeds = ([int(s) for s in args.seed_list.split(",")]
             if args.seed_list else list(range(args.seeds)))
    targets = args.targets.split(",")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows_csv = outdir / "rerun_rows.csv"
    weights_csv = outdir / "weights_rows.csv"

    def log(msg):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    def append_row(row: dict):
        df = pd.DataFrame([row])
        df.to_csv(rows_csv, mode="a", header=not rows_csv.exists(), index=False)

    def append_weights(seed, target, attack, weights):
        recs = [
            {"seed": seed, "target": target, "attack": attack, **w}
            for w in weights
        ]
        df = pd.DataFrame(recs)
        df.to_csv(weights_csv, mode="a", header=not weights_csv.exists(), index=False)

    # ---- data + models (fixed) ----
    from adversim.data.nslkdd import NSLKDDDataset
    from adversim.models.mlp import MLPIDS
    from adversim.models.random_forest import RandomForestIDS
    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.evaluation.metrics import attack_success_rate, perturbation_distance

    log("Loading NSL-KDD...")
    ds = NSLKDDDataset()
    ds.load_and_preprocess()
    mask = ds.feature_mask
    mutable_idx = np.where(mask)[0]
    mutable_names = [ds.feature_names[i] for i in mutable_idx]
    constraints = FeatureConstraints(mask=mask)

    models = {}
    if "mlp" in targets:
        mlp = MLPIDS(n_features=ds.n_features)
        mlp.load("models/saved/mlp_nslkdd.pt")
        models["mlp"] = mlp
    if "rf" in targets:
        rf = RandomForestIDS()
        rf.load("models/saved/rf_nslkdd.pkl")
        rf.model.n_jobs = 1  # single-row queries: ~3x faster than n_jobs=-1
        models["rf"] = rf

    # Fixed attack sample set (identical across seeds)
    X_all = ds.X_test[ds.y_test == 1]
    n = min(args.n_samples, len(X_all))
    idx = np.random.RandomState(42).choice(len(X_all), n, replace=False)
    X = X_all[idx].astype(np.float32)
    log(f"Using {n} fixed attack samples; {len(mutable_idx)} mutable features")

    # ---- attack factories ----
    from adversim.attacks.fgsm import FGSMAttack
    from adversim.attacks.pgd import PGDAttack
    from adversim.attacks.jsma import JSMAAttack
    from adversim.attacks.zoo import ZOOAttack
    from adversim.attacks.nes import NESAttack
    from adversim.attacks.rl_agent import RLAttack

    def run_cell(target, attack_name, seed, model):
        """Build, train (if RL), generate, and score one attack cell."""
        set_all_seeds(seed)
        if attack_name == "fgsm":
            atk = FGSMAttack(model, constraints, eps=0.1)
        elif attack_name == "pgd":
            atk = PGDAttack(model, constraints, eps=0.1, max_iter=100)
        elif attack_name == "jsma":
            atk = JSMAAttack(model, constraints, theta=0.1, gamma=1.0)
        elif attack_name == "zoo":
            atk = ZOOAttack(model, constraints, max_iter=50, nb_parallel=1)
        elif attack_name == "nes":
            atk = NESAttack(model, constraints, iterations=200, sigma=0.01)
        elif attack_name in ("rl_ppo", "rl_dqn"):
            algo = "ppo" if attack_name == "rl_ppo" else "dqn"
            steps = args.rl_steps_ppo if algo == "ppo" else args.rl_steps_dqn
            atk = RLAttack(model, constraints, dataset=ds, algorithm=algo,
                           total_timesteps=steps)
            # seed the SB3 agent at construction for reproducible-but-varying training
            atk.train(total_timesteps=steps, seed=seed)
        else:
            raise ValueError(attack_name)

        X_adv = atk.generate(X)
        asr = attack_success_rate(model, X_adv)
        l2 = perturbation_distance(X, X_adv, norm="l2")
        linf = perturbation_distance(X, X_adv, norm="linf")
        weights = feature_weights(X, X_adv, mutable_idx, mutable_names)
        return asr, l2, linf, weights

    # deterministic (run once) then stochastic (per seed), cheap -> expensive
    plan = {
        "mlp": {
            "deterministic": ["fgsm", "pgd", "jsma"],
            "stochastic": ["rl_ppo", "rl_dqn", "nes", "zoo"],
        },
        "rf": {
            "deterministic": [],
            "stochastic": ["rl_dqn", "rl_ppo", "zoo", "nes"],
        },
    }

    restrict = set(a for a in args.attacks.split(",") if a)
    for target in targets:
        model = models[target]
        # deterministic first
        for atk_name in plan[target]["deterministic"]:
            if restrict and atk_name not in restrict:
                continue
            t0 = time.time()
            try:
                asr, l2, linf, weights = run_cell(target, atk_name, 0, model)
                append_row({"target": target, "attack": atk_name, "seed": "det",
                            "asr": round(asr, 4), "l2": round(l2, 6),
                            "linf": round(linf, 6), "n": n,
                            "secs": round(time.time() - t0, 1)})
                append_weights("det", target, atk_name, weights[:10])
                log(f"DONE {target}/{atk_name} [det]  ASR={asr:.1%} "
                    f"L2={l2:.4f} ({time.time()-t0:.0f}s)")
            except Exception as e:
                log(f"FAIL {target}/{atk_name} [det]: {e}")
        # stochastic: all seeds of a cell before next cell
        for atk_name in plan[target]["stochastic"]:
            if restrict and atk_name not in restrict:
                continue
            for seed in seeds:
                t0 = time.time()
                try:
                    asr, l2, linf, weights = run_cell(target, atk_name, seed, model)
                    append_row({"target": target, "attack": atk_name, "seed": seed,
                                "asr": round(asr, 4), "l2": round(l2, 6),
                                "linf": round(linf, 6), "n": n,
                                "secs": round(time.time() - t0, 1)})
                    append_weights(seed, target, atk_name, weights[:10])
                    log(f"DONE {target}/{atk_name} seed={seed}  ASR={asr:.1%} "
                        f"L2={l2:.4f} ({time.time()-t0:.0f}s)")
                except Exception as e:
                    log(f"FAIL {target}/{atk_name} seed={seed}: {e}")

    log("ALL DONE")


if __name__ == "__main__":
    main()
