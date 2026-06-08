"""Step 1 -- JSMA perturbation-weight distribution for each of the 3
target-model checkpoints (NSL-KDD random split), to determine each
model's own top-2 "critical pair" before any retraining happens.

Same feature_weights() metric as scripts/rerun_seeds.py /
scripts/measure_hardening_round1_migration.py (mean |delta| per mutable
feature, normalized mass fraction), same attack-sample draw convention
(RandomState(42) over X_test[y_test==1], N=1000), same full 16-feature
Tier-1 mask. No retraining -- these are the existing checkpoints from earlier training rounds.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_SAMPLES = 1000
MODELS = [0, 1, 2]


def feature_weights(X, X_adv, mutable_idx, mutable_names):
    diff = np.abs(X_adv - X)
    mean_change = diff.mean(axis=0)
    mut = mean_change[mutable_idx]
    total = float(mut.sum())
    frac = mut / total if total > 0 else np.zeros_like(mut)
    order = np.argsort(mut)[::-1]
    return [
        {"feature": mutable_names[k], "mean_abs_delta": round(float(mut[k]), 5),
         "mass_fraction": round(float(frac[k]), 5)}
        for k in order
    ]


def main() -> int:
    from adversim.data.nslkdd import NSLKDDDataset
    from adversim.models.mlp import MLPIDS
    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.attacks.jsma import JSMAAttack

    ds = NSLKDDDataset(split="random")
    ds.load_and_preprocess()
    feature_names = ds.feature_names
    full_mask = ds.feature_mask
    full_mutable_idx = np.where(full_mask)[0]
    full_mutable_names = [feature_names[i] for i in full_mutable_idx]

    X_test_full = ds.X_test
    y_test = ds.y_test
    X_all_full = X_test_full[y_test == 1]
    idx = np.random.RandomState(42).choice(
        len(X_all_full), min(N_SAMPLES, len(X_all_full)), replace=False)
    X_attack = X_all_full[idx].astype(np.float32)

    rows = []
    for model in MODELS:
        ckpt = f"models/saved/mlp_nslkdd_random_fullfeature_seed{model}.pt"
        mlp = MLPIDS(n_features=ds.n_features)
        mlp.load(ckpt)
        constraints = FeatureConstraints(mask=full_mask)
        atk = JSMAAttack(mlp, constraints, theta=0.1, gamma=1.0)
        X_adv = atk.generate(X_attack)
        w = feature_weights(X_attack, X_adv, full_mutable_idx, full_mutable_names)
        for r in w:
            rows.append({"model": model, "checkpoint": ckpt, **r})
        top2 = sum(r["mass_fraction"] for r in w[:2])
        print(f"model {model}: top-5 = {[(r['feature'], r['mass_fraction']) for r in w[:5]]}")
        print(f"model {model}: top-2 = {w[0]['feature']}+{w[1]['feature']} = {top2:.4f}")

    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/multimodel_saliency.csv", index=False)
    print("\nWrote results/multimodel_saliency.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
