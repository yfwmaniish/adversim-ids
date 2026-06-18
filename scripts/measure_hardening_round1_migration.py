"""Part 2, Round 1 -- migration check.

Does removing JSMA's top-2 targets (num_root, num_access_files) make it
migrate to the next-most-salient feature(s), or does it just lose
effectiveness? Recomputes the perturbation-weight distribution (mean |delta|
per mutable feature, normalized to a mass fraction -- the exact metric
`scripts/rerun_seeds.py::feature_weights()` used to produce RESULTS.md's
original JSMA-weight table, e.g. num_root 49.7%/num_access_files 32.5%)
against:
  (a) the full-feature model (16 mutable features) -- the baseline
      distribution being compared against.
  (b) the num_root/num_access_files-ablated model from an earlier hardening pass
      (models/saved/mlp_nslkdd_{split}_ablated_seed{0..4}.pt, 14 mutable
      features) -- 5 seeds, mean +/- SD.

Both NSL-KDD protocols. Does not modify any attack implementation or the
constraint mask; reuses the existing ablated checkpoints, does not retrain.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DROP_FEATURES = ["num_root", "num_access_files"]
N_SAMPLES = 1000
SEEDS = list(range(5))


def feature_weights(X, X_adv, mutable_idx, mutable_names):
    """Verbatim methodology from scripts/rerun_seeds.py::feature_weights()."""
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

    all_rows = []

    for split in ["random", "official"]:
        print(f"\n=== {split} split ===")
        ds = NSLKDDDataset(split=split)
        ds.load_and_preprocess()
        feature_names = ds.feature_names
        X_test_full = ds.X_test
        y_test = ds.y_test
        full_mask = ds.feature_mask
        full_mutable_idx = np.where(full_mask)[0]
        full_mutable_names = [feature_names[i] for i in full_mutable_idx]

        X_all_full = X_test_full[y_test == 1]
        idx = np.random.RandomState(42).choice(
            len(X_all_full), min(N_SAMPLES, len(X_all_full)), replace=False)
        X_attack_full = X_all_full[idx].astype(np.float32)

        # ---- (a) full-feature model ----
        full_ckpt = ("models/saved/mlp_nslkdd.pt" if split == "random"
                     else "models/saved/mlp_nslkdd_official_seed0.pt")
        mlp_full = MLPIDS(n_features=ds.n_features)
        mlp_full.load(full_ckpt)
        constraints_full = FeatureConstraints(mask=full_mask)
        atk_full = JSMAAttack(mlp_full, constraints_full, theta=0.1, gamma=1.0)
        X_adv_full = atk_full.generate(X_attack_full)
        w_full = feature_weights(X_attack_full, X_adv_full, full_mutable_idx, full_mutable_names)
        for r in w_full:
            all_rows.append({"split": split, "model": "full_feature", "seed": "single",
                              **r})
        top2_full = sum(r["mass_fraction"] for r in w_full[:2])
        print(f"  full-feature model ({full_ckpt}): top-5 = "
              f"{[(r['feature'], r['mass_fraction']) for r in w_full[:5]]}")
        print(f"  full-feature top-2 concentration = {top2_full:.4f}")

        # ---- (b) ablated model, 5 seeds ----
        drop_idx = [feature_names.index(f) for f in DROP_FEATURES]
        keep_idx = [i for i in range(len(feature_names)) if i not in drop_idx]
        kept_names = [feature_names[i] for i in keep_idx]
        orig_mutable = set(ds.mutable_feature_names)
        reduced_mutable = orig_mutable - set(DROP_FEATURES)
        reduced_mask = np.array([n in reduced_mutable for n in kept_names])
        reduced_mutable_idx = np.where(reduced_mask)[0]
        reduced_mutable_names = [kept_names[i] for i in reduced_mutable_idx]
        X_attack_reduced = X_attack_full[:, keep_idx]
        constraints_reduced = FeatureConstraints(mask=reduced_mask)

        for seed in SEEDS:
            ckpt = f"models/saved/mlp_nslkdd_{split}_ablated_seed{seed}.pt"
            mlp_ab = MLPIDS(n_features=len(keep_idx))
            mlp_ab.load(ckpt)
            atk_ab = JSMAAttack(mlp_ab, constraints_reduced, theta=0.1, gamma=1.0)
            X_adv_ab = atk_ab.generate(X_attack_reduced)
            w_ab = feature_weights(X_attack_reduced, X_adv_ab, reduced_mutable_idx, reduced_mutable_names)
            for r in w_ab:
                all_rows.append({"split": split, "model": "ablated_num_root_num_access_files",
                                  "seed": seed, **r})
            top2_ab = sum(r["mass_fraction"] for r in w_ab[:2])
            print(f"  ablated seed={seed}: top-5 = "
                  f"{[(r['feature'], r['mass_fraction']) for r in w_ab[:5]]}  top-2 conc={top2_ab:.4f}")

    df = pd.DataFrame(all_rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/hardening_round1_weights.csv", index=False)
    print("\nWrote results/hardening_round1_weights.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
