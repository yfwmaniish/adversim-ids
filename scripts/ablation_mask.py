"""Unconstrained vs. constrained ablation (feature mask ON vs OFF).

This is the experiment that directly demonstrates AdverSim-IDS's central claim:
that enforcing the protocol-aware feature constraint mask is what suppresses
attack success rate. Prior work only *infers* this by comparing against other
papers' unconstrained numbers; here we hold the entire pipeline fixed
(same model, same samples, same attack hyperparameters) and toggle only the
mask, so the ASR delta is attributable to the constraint alone.

  constrained   : real mutable mask (16/122 NSL-KDD)   -> paper's numbers
  unconstrained : all features mutable (mask = all True)

White-box + black-box gradient/query attacks are covered (FGSM, PGD, JSMA, NES).
RL attacks are excluded because toggling the mask changes the action-space
dimensionality, which would require retraining and confound the comparison.

Usage:
    python scripts/ablation_mask.py --n-samples 1000 --seed 42
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-samples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="results/ablation_mask.csv")
    args = ap.parse_args()

    import torch
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    from adversim.data.nslkdd import NSLKDDDataset
    from adversim.models.mlp import MLPIDS
    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.evaluation.metrics import attack_success_rate, perturbation_distance
    from adversim.attacks.fgsm import FGSMAttack
    from adversim.attacks.pgd import PGDAttack
    from adversim.attacks.jsma import JSMAAttack
    from adversim.attacks.nes import NESAttack

    def log(m):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {m}", flush=True)

    log("Loading NSL-KDD...")
    ds = NSLKDDDataset()
    ds.load_and_preprocess()

    real_mask = ds.feature_mask
    all_mask = np.ones_like(real_mask, dtype=bool)  # unconstrained: every feature mutable
    n_mut_real = int(real_mask.sum())
    n_total = len(real_mask)

    mlp = MLPIDS(n_features=ds.n_features)
    mlp.load("models/saved/mlp_nslkdd.pt")

    X_all = ds.X_test[ds.y_test == 1]
    n = min(args.n_samples, len(X_all))
    idx = np.random.RandomState(42).choice(len(X_all), n, replace=False)
    X = X_all[idx].astype(np.float32)
    log(f"{n} samples | constrained={n_mut_real}/{n_total} mutable | "
        f"unconstrained={n_total}/{n_total} mutable")

    settings = {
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

    rows = []
    for atk_name in ["fgsm", "pgd", "jsma", "nes"]:
        for cond, constraints in settings.items():
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            t0 = time.time()
            atk = build(atk_name, constraints)
            X_adv = atk.generate(X)
            asr = attack_success_rate(mlp, X_adv)
            l2 = perturbation_distance(X, X_adv, norm="l2")
            linf = perturbation_distance(X, X_adv, norm="linf")
            rows.append({
                "attack": atk_name, "condition": cond,
                "n_mutable": int(constraints.mask.sum()),
                "asr": round(asr, 4), "l2": round(l2, 6), "linf": round(linf, 6),
            })
            log(f"{atk_name:5s} {cond:13s} ASR={asr:6.1%} L2={l2:.4f} ({time.time()-t0:.0f}s)")

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    # tidy side-by-side summary
    piv = df.pivot(index="attack", columns="condition", values="asr")
    piv["asr_multiplier"] = (piv["unconstrained"] / piv["constrained"].replace(0, np.nan)).round(1)
    print("\n=== ABLATION SUMMARY (ASR) ===")
    print(piv.to_string())
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
