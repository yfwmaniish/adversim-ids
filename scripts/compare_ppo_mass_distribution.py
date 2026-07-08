"""Part 2 -- PPO perturbation-mass distribution on NSL-KDD vs.
CICIDS2017, using the same feature_weights() metric applied to JSMA
elsewhere in this project (mean |delta| per mutable feature, normalised to
a mass fraction). Tests whether PPO -- nominally dense (it perturbs every
mutable feature continuously) -- is in practice concentrating its
perturbation on a small number of features on one dataset and not the
other.

Reads persisted per-sample arrays (X_clean, X_adv) directly -- no new
attack runs.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def feature_weights(X, X_adv, mutable_idx, mutable_names):
    diff = np.abs(X_adv - X)
    mean_change = diff.mean(axis=0)
    mut = mean_change[mutable_idx]
    total = float(mut.sum())
    frac = mut / total if total > 0 else np.zeros_like(mut)
    order = np.argsort(mut)[::-1]
    return [
        {"feature": mutable_names[k], "mean_abs_delta": round(float(mut[k]), 6),
         "mass_fraction": round(float(frac[k]), 6)}
        for k in order
    ]


def main() -> int:
    from adversim.data.nslkdd import NSLKDDDataset
    from adversim.data.cicids2017 import CICIDS2017Dataset

    results = {}

    # NSL-KDD, random split, mlp source, rl_ppo
    ds = NSLKDDDataset(split="random")
    ds.load_and_preprocess()
    feature_names = ds.feature_names
    mask = ds.feature_mask
    mutable_idx = np.where(mask)[0]
    mutable_names = [feature_names[i] for i in mutable_idx]

    cell_dirs = sorted(ROOT.glob("results/per_sample/nsl-kdd__random__mlp__rl_ppo__seed*"))
    if not cell_dirs:
        print("NSL-KDD mlp/rl_ppo: NO PERSISTED DATA YET")
    else:
        agg_mass = {n: [] for n in mutable_names}
        for d in cell_dirs:
            npz = np.load(d / "arrays.npz")
            X_clean, X_adv = npz["X_clean"], npz["X_adv"]
            w = feature_weights(X_clean, X_adv, mutable_idx, mutable_names)
            for r in w:
                agg_mass[r["feature"]].append(r["mass_fraction"])
        rows = [{"feature": n, "mass_fraction_mean": round(float(np.mean(v)), 4)}
                 for n, v in agg_mass.items()]
        rows.sort(key=lambda r: -r["mass_fraction_mean"])
        results["nsl-kdd_random_mlp_rl_ppo"] = rows
        print("=== NSL-KDD random, MLP-source PPO, mass distribution (mean over seeds) ===")
        top5 = rows[:5]
        for r in top5:
            print(f"  {r['feature']:25s} {r['mass_fraction_mean']*100:.2f}%")
        top2 = sum(r["mass_fraction_mean"] for r in rows[:2])
        print(f"  top-2 concentration: {top2*100:.2f}%")
        n_over_1pct = sum(1 for r in rows if r["mass_fraction_mean"] > 0.01)
        print(f"  features with >1% mass: {n_over_1pct} of {len(rows)}")

    # CICIDS2017 original, random split, mlp source, rl_ppo (already persisted)
    dsc = CICIDS2017Dataset()
    dsc.load_and_preprocess()
    feature_names_c = dsc.feature_names
    mask_c = dsc.feature_mask
    mutable_idx_c = np.where(mask_c)[0]
    mutable_names_c = [feature_names_c[i] for i in mutable_idx_c]

    cell_dirs_c = sorted(ROOT.glob("results/per_sample/cicids2017__random__mlp__rl_ppo__seed*"))
    if not cell_dirs_c:
        print("CICIDS2017 mlp/rl_ppo: NO PERSISTED DATA")
    else:
        agg_mass_c = {n: [] for n in mutable_names_c}
        for d in cell_dirs_c:
            npz = np.load(d / "arrays.npz")
            X_clean, X_adv = npz["X_clean"], npz["X_adv"]
            w = feature_weights(X_clean, X_adv, mutable_idx_c, mutable_names_c)
            for r in w:
                agg_mass_c[r["feature"]].append(r["mass_fraction"])
        rows_c = [{"feature": n, "mass_fraction_mean": round(float(np.mean(v)), 4)}
                   for n, v in agg_mass_c.items()]
        rows_c.sort(key=lambda r: -r["mass_fraction_mean"])
        results["cicids2017_random_mlp_rl_ppo"] = rows_c
        print("\n=== CICIDS2017 (original) random, MLP-source PPO, mass distribution (mean over seeds) ===")
        for r in rows_c[:5]:
            print(f"  {r['feature']:25s} {r['mass_fraction_mean']*100:.2f}%")
        top2_c = sum(r["mass_fraction_mean"] for r in rows_c[:2])
        print(f"  top-2 concentration: {top2_c*100:.2f}%")
        n_over_1pct_c = sum(1 for r in rows_c if r["mass_fraction_mean"] > 0.01)
        print(f"  features with >1% mass: {n_over_1pct_c} of {len(rows_c)}")

    # Save combined CSV
    all_rows = []
    for key, rows in results.items():
        for r in rows:
            all_rows.append({"cell": key, **r})
    pd.DataFrame(all_rows).to_csv(ROOT / "results" / "ppo_mass_distribution.csv", index=False)
    print("\nWrote results/ppo_mass_distribution.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
