"""Perturbation magnitude comparison, normalised across
datasets with different mutable-feature counts (NSL-KDD: 16, CICIDS2017:
22). Normalisation: L2 as a fraction of the maximum possible L2 under the
epsilon budget for a fully-saturated perturbation across every mutable
feature (eps * sqrt(n_mutable)) -- this gives a 0-1 "fraction of budget
used" figure that is directly comparable regardless of how many mutable
features each dataset has. Linf is already directly comparable (bounded by
eps=0.1 on both datasets regardless of mutable-feature count).

Reads L2/Linf directly from the asr_seeds_*.csv shards (already computed by
run_attack_suite.py's perturbation_distance() calls) -- no new experiments.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EPS = 0.1
N_MUTABLE = {"nsl-kdd": 16, "cicids2017": 22, "cicids2017-corrected": 22}

SOURCES = [
    ("nsl-kdd", "results/asr_seeds_mlp_random_persisted.csv", "mlp"),
    ("cicids2017", "results/asr_seeds_cic_orig_mlp.csv", "mlp"),
    ("cicids2017", "results/asr_seeds_cic_orig_zoo.csv", "mlp"),
    ("cicids2017", "results/asr_seeds_cic_orig_mlp_rl.csv", "mlp"),
    ("cicids2017-corrected", "results/asr_seeds_cic_corr_mlp.csv", "mlp"),
    ("cicids2017-corrected", "results/asr_seeds_cic_corr_zoo.csv", "mlp"),
    ("cicids2017-corrected", "results/asr_seeds_cic_corr_mlp_rl.csv", "mlp"),
]


def main() -> int:
    frames = []
    for ds, path, target in SOURCES:
        p = ROOT / path
        if not p.exists():
            print(f"MISSING: {path}")
            continue
        d = pd.read_csv(p, converters={"attack": str, "seed": str})
        d = d[(d.target == target) & (d.status == "ok" if "status" in d.columns else True)]
        d = d[d.attack != "no_attack"]
        d["dataset"] = ds
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["max_l2"] = df["dataset"].map(N_MUTABLE).apply(lambda n: EPS * (n ** 0.5))
    df["l2_frac_of_budget"] = df["l2"] / df["max_l2"]

    agg = df.groupby(["dataset", "attack"]).agg(
        l2_mean=("l2", "mean"), l2_frac_mean=("l2_frac_of_budget", "mean"),
        linf_mean=("linf", "mean"), n=("l2", "count"),
    ).reset_index()
    pd.set_option("display.width", 200)
    print(agg.to_string(index=False))
    agg.to_csv(ROOT / "results" / "perturbation_magnitude_comparison.csv", index=False)
    print("\nWrote results/perturbation_magnitude_comparison.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
