"""Rerun the CICIDS2017 benchmark after switching to MinMaxScaler [0,1].

The previous CICIDS numbers were corrupted: features were StandardScaler'd
(mean 0, values outside [0,1]) while apply_constraint_mask clips to [0,1],
so every adversarial vector was clipped independently of the attack -> the
constraint mask was silently violated and L2 collapsed to a constant ~5.95.

With MinMaxScaler the [0,1] clip is a no-op on unperturbed features, so the
mask is respected and L2/ASR are real. Models are retrained on the re-scaled
data (the old .pt/.pkl were fit on StandardScaler'd features).

Usage:
    python scripts/rerun_cicids.py --n-samples 500 --seed 42
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-samples", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="results/cicids2017_benchmark.csv")
    args = ap.parse_args()

    import torch
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    from adversim.data.cicids2017 import CICIDS2017Dataset
    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.models.mlp import MLPIDS
    from adversim.models.random_forest import RandomForestIDS
    from adversim.evaluation.metrics import attack_success_rate, perturbation_distance
    from adversim.attacks.fgsm import FGSMAttack
    from adversim.attacks.pgd import PGDAttack
    from adversim.attacks.jsma import JSMAAttack
    from adversim.attacks.nes import NESAttack

    def log(m):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {m}", flush=True)

    log("Loading + preprocessing CICIDS2017 (MinMaxScaler)...")
    ds = CICIDS2017Dataset()
    ds.load_and_preprocess()
    log(f"Features={ds.n_features} Mutable={ds.n_mutable} "
        f"Xtrain={ds.X_train.shape} Xtest={ds.X_test.shape} "
        f"range=[{ds.X_train.min():.3f},{ds.X_train.max():.3f}]")

    constraints = FeatureConstraints(mask=ds.feature_mask)

    log("Training MLP...")
    mlp = MLPIDS(n_features=ds.n_features)
    mlp.fit(ds.X_train, ds.y_train)
    acc_mlp = mlp.evaluate(ds.X_test, ds.y_test)["accuracy"]
    mlp.save("models/saved/mlp_cicids2017.pt")
    log(f"MLP accuracy: {acc_mlp:.2%}")

    log("Training RF...")
    rf = RandomForestIDS()
    rf.fit(ds.X_train, ds.y_train)
    acc_rf = rf.evaluate(ds.X_test, ds.y_test)["accuracy"]
    rf.save("models/saved/rf_cicids2017.pkl")
    rf.model.n_jobs = 1  # faster single-row queries during attacks
    log(f"RF accuracy: {acc_rf:.2%}")

    X_all = ds.X_test[ds.y_test == 1]
    n = min(args.n_samples, len(X_all))
    idx = np.random.RandomState(42).choice(len(X_all), n, replace=False)
    X = X_all[idx].astype(np.float32)
    log(f"Using {n} attack samples")

    rows = []

    def run(model, model_name, atk_name, atk):
        np.random.seed(args.seed)
        t0 = time.time()
        X_adv = atk.generate(X)
        asr = attack_success_rate(model, X_adv)
        l2 = perturbation_distance(X, X_adv, norm="l2")
        linf = perturbation_distance(X, X_adv, norm="linf")
        rows.append({
            "dataset": "CICIDS2017", "model": model_name, "attack": atk_name,
            "asr": round(asr, 4), "l2_mean": round(l2, 6), "linf_mean": round(linf, 6),
            "acc": round(acc_mlp if model_name == "MLP" else acc_rf, 4),
        })
        log(f"{model_name}/{atk_name}: ASR={asr:.1%} L2={l2:.4f} Linf={linf:.4f} "
            f"({time.time()-t0:.0f}s)")

    log("--- MLP attacks ---")
    run(mlp, "MLP", "fgsm", FGSMAttack(mlp, constraints, eps=0.1))
    run(mlp, "MLP", "pgd", PGDAttack(mlp, constraints, eps=0.1, max_iter=100))
    run(mlp, "MLP", "jsma", JSMAAttack(mlp, constraints, theta=0.1, gamma=1.0))
    run(mlp, "MLP", "nes", NESAttack(mlp, constraints, iterations=200, sigma=0.01))

    log("--- RF attacks ---")
    run(rf, "RF", "nes", NESAttack(rf, constraints, iterations=200, sigma=0.01))

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print("\n=== CICIDS2017 (MinMaxScaler, mask respected) ===")
    print(df.to_string(index=False))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
