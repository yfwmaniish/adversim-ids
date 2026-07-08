"""Recomputes Table D (results/paper_tables.md) against the 5-seed
aggregate full-feature baseline instead of model 0's single-run baseline,
with a proper two-sample significance test per row (Welch's t-test and
Mann-Whitney U, n=5 vs n=5). Resolves whether SELECTION_CRITERION.md's
"logged_in alone backfires" claim survives comparison against a properly
uncertain baseline rather than one checkpoint.

No new experiments -- reads existing per-seed values from
results/fullfeature_seedmatched_jsma.csv, results/single_feature_ablation_jsma.csv,
results/noroot_pair_ablation_jsma.csv and results/multimodel_hardening_jsma.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, ttest_ind

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ff = pd.read_csv(ROOT / "results" / "fullfeature_seedmatched_jsma.csv")
    s1 = pd.read_csv(ROOT / "results" / "single_feature_ablation_jsma.csv")
    s3 = pd.read_csv(ROOT / "results" / "noroot_pair_ablation_jsma.csv")
    j = pd.read_csv(ROOT / "results" / "multimodel_hardening_jsma.csv")

    conditions = {
        "num_root alone": ("single", "single_num_root"),
        "num_access_files alone": ("single", "single_num_access_files"),
        "logged_in alone": ("single", "single_logged_in"),
        "no num_root (naf+logged_in)": ("noroot", "nopair_num_access_files_logged_in"),
        "pair A (root+logged_in)": ("pair", "pair_A_num_root_logged_in"),
        "pair B (root+naf)": ("pair", "pair_B_num_root_num_access_files"),
    }

    rows = []
    for split in ["random", "official"]:
        baseline = ff[ff.split == split].sort_values("seed").asr_conditional.values * 100
        for label, (kind, key) in conditions.items():
            if kind == "single":
                sub = s1[(s1.condition == key) & (s1.split == split)].sort_values("seed")
            elif kind == "noroot":
                sub = s3[(s3.condition == key) & (s3.split == split)].sort_values("seed")
            else:
                sub = j[(j.pair == key) & (j.split == split)].sort_values("seed")
            ablated = sub.asr_conditional.values * 100

            diff = ablated.mean() - baseline.mean()
            se = np.sqrt(baseline.var(ddof=1) / len(baseline) + ablated.var(ddof=1) / len(ablated))
            t, p_t = ttest_ind(ablated, baseline, equal_var=False)
            u, p_u = mannwhitneyu(ablated, baseline, alternative="two-sided")
            reduction = baseline.mean() / ablated.mean() if ablated.mean() else float("inf")
            significant = (p_t < 0.05) and (p_u < 0.05)
            weakly_sig = (p_t < 0.05) or (p_u < 0.05)
            verdict = "separated" if significant else ("weakly separated" if weakly_sig else "not distinguishable")

            rows.append({
                "split": split, "condition": label,
                "baseline_mean": round(baseline.mean(), 2), "baseline_sd": round(baseline.std(ddof=1), 2),
                "ablated_mean": round(ablated.mean(), 2), "ablated_sd": round(ablated.std(ddof=1), 2),
                "diff": round(diff, 2), "se_diff": round(se, 2),
                "reduction_5v5": round(reduction, 2),
                "welch_p": round(p_t, 4), "mannwhitney_p": round(p_u, 4),
                "verdict": verdict,
            })
            print(f"{split:8s} {label:32s} baseline={baseline.mean():6.2f}+/-{baseline.std(ddof=1):5.2f}  "
                  f"ablated={ablated.mean():6.2f}+/-{ablated.std(ddof=1):5.2f}  reduction={reduction:8.2f}x  "
                  f"Welch p={p_t:.3f} MWU p={p_u:.3f}  [{verdict}]")

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "table_d_5seed_baseline_comparison.csv", index=False)
    print("\nWrote results/table_d_5seed_baseline_comparison.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
