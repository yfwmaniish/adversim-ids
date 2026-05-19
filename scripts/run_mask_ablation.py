"""Mask on/off ablation (Stage C2) -- NSL-KDD and CICIDS2017, 5 seeds.

Extends the original scripts/ablation_mask.py (NSL-KDD-only, single seed) to
both datasets and 5 seeds for the stochastic attack, and reruns it on the
current codebase -- the original ablation's existing numbers came from the
pre-MinMaxScaler-fix CICIDS2017 pipeline for the CICIDS2017 side, which
an earlier check confirmed corrupted (results/DISCREPANCIES.md #3).

Holds the entire pipeline fixed (model, samples, attack hyperparameters) and
toggles only which features are mutable:

  constrained   : the dataset's real mutable mask
  unconstrained : every feature mutable (mask = all True)

The epsilon bound and the [0,1] clip stay active in both conditions --
FeatureConstraints always clips to (x_min, x_max) regardless of mask, so the
single manipulated variable really is which features may move, not whether
perturbation is bounded at all.

RL attacks are excluded, same reasoning as the original script: toggling the
mask changes the action-space dimensionality, which would require retraining
and confound the comparison.

Usage:
    python scripts/run_mask_ablation.py --dataset nsl-kdd
    python scripts/run_mask_ablation.py --dataset cicids2017
"""

import argparse
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


def set_all_seeds(s: int) -> None:
    import torch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="nsl-kdd", choices=["nsl-kdd", "cicids2017"])
    ap.add_argument("--split", default="random", choices=["random", "official"])
    ap.add_argument("--n-samples", type=int, default=1000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="results/ablation_mask_v2.csv")
    ap.add_argument("--persist", default=True, action=argparse.BooleanOptionalAction)
    ap.add_argument("--per-sample-root", default="results/per_sample_ablation")
    args = ap.parse_args()

    seeds = list(range(args.seeds))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def log(m):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {m}", flush=True)

    done: set[tuple] = set()
    if out.exists():
        prev = pd.read_csv(out, converters={"attack": str, "condition": str, "seed": str})
        ok = prev[prev["status"] == "ok"] if "status" in prev.columns else prev
        done = {(r.dataset, r.condition, r.attack, r.seed) for r in ok.itertuples()}
        log(f"resume: {len(done)} cells already recorded in {out}")

    from adversim.data.registry import build_dataset, model_path
    from adversim.models.mlp import MLPIDS
    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.evaluation.metrics import attack_success_rate, perturbation_distance
    from adversim.evaluation import persistence
    from adversim.attacks.fgsm import FGSMAttack
    from adversim.attacks.pgd import PGDAttack
    from adversim.attacks.jsma import JSMAAttack
    from adversim.attacks.nes import NESAttack

    log(f"Loading {args.dataset} (split={args.split}) ...")
    ds = build_dataset(args.dataset, args.split)
    ds.load_and_preprocess()

    real_mask = ds.feature_mask
    all_mask = np.ones_like(real_mask, dtype=bool)
    n_mut_real = int(real_mask.sum())
    n_total = len(real_mask)
    log(f"constrained={n_mut_real}/{n_total} mutable | unconstrained={n_total}/{n_total}")

    mlp = MLPIDS(n_features=ds.n_features)
    mlp.load(model_path(args.dataset, args.split, "mlp", seed=0))

    X_all = ds.X_test[ds.y_test == 1]
    n = min(args.n_samples, len(X_all))
    idx = np.random.RandomState(42).choice(len(X_all), n, replace=False)
    X = X_all[idx].astype(np.float32)
    log(f"{n} attack samples")

    conditions = {
        "constrained": FeatureConstraints(mask=real_mask),
        "unconstrained": FeatureConstraints(mask=all_mask),
    }

    def build(name, constraints):
        if name == "fgsm":
            return FGSMAttack(mlp, constraints, eps=0.1)
        if name == "pgd":
            return PGDAttack(mlp, constraints, eps=0.1, max_iter=100)
        if name == "jsma":
            return JSMAAttack(mlp, constraints, theta=0.1, gamma=1.0)
        if name == "nes":
            return NESAttack(mlp, constraints, iterations=200, sigma=0.01)
        raise ValueError(name)

    ATTACK_PARAMS = {
        "fgsm": {"eps": 0.1}, "pgd": {"eps": 0.1, "max_iter": 100},
        "jsma": {"theta": 0.1, "gamma": 1.0}, "nes": {"iterations": 200, "sigma": 0.01},
    }
    DETERMINISTIC = {"fgsm", "pgd", "jsma"}

    for atk_name in ["fgsm", "pgd", "jsma", "nes"]:
        for cond, constraints in conditions.items():
            cell_seeds = [0] if atk_name in DETERMINISTIC else seeds
            for seed in cell_seeds:
                seed_label = "det" if atk_name in DETERMINISTIC else seed
                key = (args.dataset, cond, atk_name, str(seed_label))
                if key in done:
                    log(f"skip (done) {atk_name}/{cond} seed={seed_label}")
                    continue
                t0 = time.time()
                try:
                    set_all_seeds(seed)
                    atk = build(atk_name, constraints)
                    X_adv = atk.generate(X)

                    pre = mlp.predict(X)
                    post = mlp.predict(X_adv)
                    asr = attack_success_rate(mlp, X_adv)
                    detected = pre == 1
                    n_detected = int(detected.sum())
                    asr_cond = (float(np.mean(post[detected] == 0))
                                if n_detected else float("nan"))
                    l2 = perturbation_distance(X, X_adv, norm="l2")
                    linf = perturbation_distance(X, X_adv, norm="linf")
                    elapsed = time.time() - t0

                    row = {
                        "dataset": args.dataset, "attack": atk_name, "condition": cond,
                        "seed": seed_label, "n_mutable": int(constraints.mask.sum()),
                        "n_total": n_total,
                        "asr": round(asr, 6), "asr_conditional": round(asr_cond, 6),
                        "l2": round(l2, 6), "linf": round(linf, 6), "n": len(X),
                        "secs": round(elapsed, 1), "status": "ok",
                    }
                    pd.DataFrame([row]).to_csv(out, mode="a",
                                                header=not out.exists(), index=False)
                    log(f"{atk_name:5s} {cond:13s} seed={seed_label}  ASR={asr:6.1%} "
                        f"cond={asr_cond:6.1%} L2={l2:.4f} ({elapsed:.0f}s)")

                    if args.persist:
                        proba_clean = mlp.predict_proba(X)
                        proba_adv = mlp.predict_proba(X_adv)
                        persistence.save_cell(
                            root=args.per_sample_root,
                            dataset=args.dataset, split=f"ablation_{cond}",
                            model_name="mlp", attack=atk_name, seed=seed_label,
                            X_clean=X, X_adv=X_adv,
                            y_true=np.ones(len(X), dtype=np.int32),
                            pred_clean=pre, pred_adv=post,
                            proba_clean=proba_clean, proba_adv=proba_adv,
                            mutable_feature_names=[
                                ds.feature_names[i]
                                for i in np.where(constraints.mask)[0]
                            ] if cond == "constrained" else None,
                            attack_params=ATTACK_PARAMS.get(atk_name, {}),
                            extra_meta={"condition": cond, "asr": row["asr"]},
                        )
                except Exception as e:
                    pd.DataFrame([{
                        "dataset": args.dataset, "attack": atk_name, "condition": cond,
                        "seed": seed_label, "status": f"FAILED: {e}",
                    }]).to_csv(out, mode="a", header=not out.exists(), index=False)
                    log(f"FAIL {atk_name}/{cond} seed={seed_label}: {e}")

    if args.persist:
        footprint = persistence.directory_footprint_bytes(args.per_sample_root)
        log(f"per-sample footprint: {args.per_sample_root} = {footprint / 1e6:.1f} MB")

    log("ablation done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
