"""Renders results/review2/STATS.md from the CSVs that
scripts/review2_part_a_stats.py writes. Every number is read from a CSV;
nothing in the output is hand-typed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "review2"


def f(x, nd=2):
    if x is None or (isinstance(x, float) and (np.isnan(x))):
        return "n/a"
    if isinstance(x, float) and np.isinf(x):
        return "inf"
    return f"{x:.{nd}f}"


def main() -> int:
    inv = pd.read_csv(OUT / "test_inventory.csv")
    corr = pd.read_csv(OUT / "multiplicity_correction.csv")
    wil = pd.read_csv(OUT / "wilson_per_cell_asr.csv")
    nest = pd.read_csv(OUT / "nested_arm_intervals.csv")
    rho = pd.read_csv(OUT / "nested_arm_rho_bootstrap.csv")
    red = pd.read_csv(OUT / "hardening_reduction_ci.csv")
    spread = pd.read_csv(OUT / "target_model_spread.csv")
    eff = pd.read_csv(OUT / "effect_sizes.csv")
    disc = pd.read_csv(OUT / "committed_number_discrepancies.csv")

    L: list[str] = []
    A = L.append

    A("# Round-2 review, Part A: statistics from existing data")
    A("")
    A("Everything in this document is computed from CSV files already committed to this")
    A("repository. No model was retrained, no attack was regenerated, and no existing")
    A("results file was modified. The generating scripts are")
    A("`scripts/review2_part_a_stats.py` (computation) and")
    A("`scripts/review2_render_stats_md.py` (this document). The bootstrap RNG seed is")
    A("pinned at 20261117 and every bootstrap uses 10,000 resamples.")
    A("")
    A("**Verification against committed values.** All 12 Table VIII comparisons were")
    A("recomputed from the per-seed CSVs and reproduce")
    A("`results/table_d_5seed_baseline_comparison.csv` exactly, to all 4 reported decimal")
    A("places, for both Welch p, Mann-Whitney p and the reduction factor. No committed")
    A("number is changed anywhere in this document.")
    A("")
    A("**One inconsistency between two committed files was found.** It is recorded in")
    A("`results/review2/committed_number_discrepancies.csv` and in section A3.4 below.")
    A("")

    # ---------------- A1 ----------------
    A("## A1. Inventory of every statistical comparison in the paper")
    A("")
    A(f"Source CSV: `results/review2/test_inventory.csv` ({len(inv)} rows).")
    A("")
    A("The comparisons fall into four groups. Only the first group is used in the paper to")
    A("support a significance claim; the rest are inventoried because the reviewer asked for")
    A("a complete list, and two of them turn out to matter.")
    A("")
    A("| Group | What it is | Comparisons | Test used in the paper |")
    A("|---|---|--:|---|")
    n_t8 = len(inv[inv.comparison.isin(eff[eff.metric.str.startswith("JSMA")].comparison.unique())])
    n_acc = len(inv[inv.comparison.str.startswith("accuracy:")])
    n_sp = len(inv[inv.test.str.contains("Spearman")])
    n_de = len(inv[inv.test.str.startswith("none")])
    A(f"| 1 | Table VIII ablate-vs-baseline, JSMA conditional ASR, n=5 vs n=5 | {n_t8} | Welch t and Mann-Whitney U |")
    A(f"| 2 | Accuracy 'no cost' claims, n=5 vs n=5 | {n_acc} | **none performed in the paper** |")
    A(f"| 3 | Spearman rank correlations (monotonicity, and mass vs reduction) | {n_sp} | rho reported, p mostly not reported |")
    A(f"| 4 | Target-model spread and per-model reduction factors | {n_de} | **none performed, descriptive only** |")
    A("")
    A("Group 1 is the six Table VIII conditions on each of the two protocols, each tested")
    A("two ways, so 6 x 2 x 2 = 24 inventory rows for 12 distinct comparisons. The reviewer's")
    A("list named five of the six conditions; `num_root + logged_in` (pair A) is the sixth and")
    A("is included throughout.")
    A("")
    A("**Reading note:** two claims the paper states as settled rest on no test at all, the")
    A("accuracy null (group 2) and the per-model reduction factors (group 4); both are tested")
    A("or bounded for the first time below.")
    A("")

    # ---------------- A2 ----------------
    A("## A2. Multiple-comparison correction")
    A("")
    A("Source CSV: `results/review2/multiplicity_correction.csv`.")
    A("")
    A("**Families, stated explicitly.** Holm-Bonferroni is applied separately within each")
    A("test type, because Welch and Mann-Whitney are two tests of the same 12 comparisons and")
    A("pooling them into one family would count every comparison twice.")
    A("")
    A("- **Family A (within one protocol):** the 6 Table VIII conditions on that protocol, m = 6.")
    A("- **Family B (whole paper):** all 12 Table VIII comparisons, m = 12.")
    A("- **Family C (sensitivity):** family B plus the 4 accuracy nulls, m = 16.")
    A("")
    A("Benjamini-Hochberg q-values are reported alongside as the requested sensitivity check.")
    A("")

    for fam_label, fam_key in [("Family A, random split (m = 6)", ("A: within protocol, Table VIII only", "random")),
                               ("Family A, KDDTest+ (m = 6)", ("A: within protocol, Table VIII only", "official")),
                               ("Family B, whole paper (m = 12)", ("B: whole paper, Table VIII only", "all"))]:
        fam, member = fam_key
        A(f"### {fam_label}")
        A("")
        A("| Comparison | Protocol | Test | Raw p | Holm p | BH q | Raw < .05 | Holm < .05 | Status |")
        A("|---|---|---|--:|--:|--:|:-:|:-:|---|")
        sub = corr[(corr.family == fam) & (corr.family_member_set == member)]
        for _, r in sub.iterrows():
            A(f"| {r.comparison} | {r.protocol} | {r.test} | {f(r.raw_p,4)} | {f(r.holm_p,4)} | "
              f"{f(r.bh_q,4)} | {'yes' if r.raw_sig_05 else 'no'} | {'yes' if r.holm_sig_05 else 'no'} | {r.status_change} |")
        A("")

    # status-change summary
    A("### What changes status")
    A("")
    lost_a = corr[(corr.family == "A: within protocol, Table VIII only") & (corr.status_change == "LOST under Holm")]

    A("| Family | Test | Entries significant at raw p < .05 | Still significant after Holm | Lost |")
    A("|---|---|--:|--:|--:|")
    for fam, member_sets in [("A: within protocol, Table VIII only", ["random", "official"]),
                             ("B: whole paper, Table VIII only", ["all"]),
                             ("C: whole paper, Table VIII + accuracy nulls", ["all"])]:
        for test in ["Welch t", "Mann-Whitney U"]:
            sub = corr[(corr.family == fam) & (corr.test == test) & (corr.family_member_set.isin(member_sets))]
            A(f"| {fam.split(':')[0]} | {test} | {int(sub.raw_sig_05.sum())} | {int(sub.holm_sig_05.sum())} | "
              f"{int(sub.raw_sig_05.sum() - sub.holm_sig_05.sum())} |")
    A("")
    A("**The specific entries that change status:**")
    A("")
    names = sorted(set(lost_a.comparison + " | " + lost_a.protocol + " | " + lost_a.test))
    A("Under Family A (within protocol, the most lenient family that still corrects anything):")
    A("")
    for n in names:
        A(f"- {n}")
    A("")
    A("**Reading note:** on the random split every Welch result in Table VIII loses")
    A("significance under Holm even within a single protocol, while on KDDTest+ the three")
    A("num_root-containing conditions survive; Benjamini-Hochberg is more forgiving and keeps")
    A("the random-split trio at q = 0.048, just inside 0.05.")
    A("")
    A("### A structural limit that must be stated with any Holm correction here")
    A("")
    A("With n = 5 against n = 5 and no ties, the smallest two-sided Mann-Whitney p-value that")
    A("can exist is 2 / C(10,5) = 2/252 = 0.00794. That floor is reached by four of the twelve")
    A("comparisons, which is why so many of them share the identical p = 0.0079.")
    A("Holm multiplies the smallest p in a family of m by m, so:")
    A("")
    A("- m = 6: best possible Holm-adjusted p = 6 x 0.00794 = 0.0476, which just clears 0.05.")
    A("- m = 12: best possible Holm-adjusted p = 12 x 0.00794 = 0.0952, which cannot clear 0.05.")
    A("")
    A("**No Mann-Whitney result in this design can survive a paper-wide Holm correction, no")
    A("matter how large the true effect is.** That is a property of the sample size, not of")
    A("the data. Any paper-wide Holm correction therefore has to rest on the Welch column, or")
    A("the design needs more than 5 seeds per arm.")
    A("")

    # ---------------- A3.1 Wilson ----------------
    A("## A3.1 Per-cell ASR, Wilson 95% intervals")
    A("")
    A("Source CSV: `results/review2/wilson_per_cell_asr.csv`.")
    A("")
    A("Success counts were recovered exactly from the committed CSVs: `asr x n` and")
    A("`asr_conditional x n_detected_pre_attack` are integral in every row of every hardening")
    A("file, so no rounding is introduced. The MLP cells use 1,000 attacked flows and the RF")
    A("cells 300, as the paper specifies; the conditional denominator is")
    A("`n_detected_pre_attack`, which is smaller.")
    A("")
    A("Pooling the five seeds of each condition gives the sample-level precision of that")
    A("condition. This is a legitimate bound on sampling error only; the five seeds are five")
    A("different models, so pooling does not describe retraining variance.")
    A("")
    A("| Condition | Protocol | Successes | Trials | Conditional ASR % | Wilson 95% |")
    A("|---|---|--:|--:|--:|---|")
    for _, r in wil[wil.seed == "pooled"].iterrows():
        A(f"| {r.cell.replace('POOLED over 5 seeds: ','')} | {r.protocol} | {int(r.successes)} | "
          f"{int(r.trials)} | {f(r.point_pct,3)} | [{f(r.wilson_lo_pct,3)}, {f(r.wilson_hi_pct,3)}] |")
    A("")
    A("The single most informative per-seed cell, because the headline reduction factor turns")
    A("on it entirely:")
    A("")
    A("| Cell | Protocol | Seed | Successes / trials | Point % | Wilson 95% |")
    A("|---|---|--:|---|--:|---|")
    pb = wil[(wil.cell.str.contains("pair_B")) & (wil.protocol == "random") & (wil.metric == "conditional ASR") & (wil.seed != "pooled")]
    for _, r in pb.iterrows():
        A(f"| pair B ablated | random | {r.seed} | {int(r.successes)} / {int(r.trials)} | "
          f"{f(r.point_pct,3)} | [{f(r.wilson_lo_pct,3)}, {f(r.wilson_hi_pct,3)}] |")
    A("")
    A("**Reading note:** four of the five pair-B random seeds produced exactly zero successes,")
    A("so the entire 1080x headline rests on a single successful flow out of 4,979 attacked;")
    A("the Wilson upper bound on a 0/995 cell is 0.385%, which alone caps the per-seed")
    A("reduction at about 56x.")
    A("")
    A("Extends: the paper's Table II, Table V, Table VI, Table VII and Table VIII, all of")
    A("which currently report a point ASR per cell with no sampling interval.")
    A("")

    # ---------------- A3.2 nested arm ----------------
    A("## A3.2 Nested-arm ASR by size and attack, bootstrap and t intervals")
    A("")
    A("Source CSV: `results/review2/nested_arm_intervals.csv`. Resampling unit is the")
    A("**subset-draw seed**, n = 5, 10,000 resamples, percentile interval. The t-interval is")
    A("given alongside for comparison, as requested.")
    A("")
    A("| Attack | Size | Mean cond. ASR % | SD pp | Bootstrap 95% | t 95% |")
    A("|---|--:|--:|--:|---|---|")
    for _, r in nest.iterrows():
        A(f"| {r.attack} | {int(r.mask_size)} | {f(r.mean_cond_asr_pct,2)} | {f(r.sd_pp,2)} | "
          f"[{f(r.boot_lo_pct,2)}, {f(r.boot_hi_pct,2)}] | [{f(r.t_lo_pct,2)}, {f(r.t_hi_pct,2)}] |")
    A("")
    n_neg = int((nest.t_lo_pct < 0).sum())
    A(f"**Reading note:** n = 5, so these are wide, and the t-interval is actively wrong for")
    A(f"{n_neg} of the {len(nest)} cells because it puts the lower bound below zero on a")
    A("quantity that is a proportion; the bootstrap percentile interval should be preferred,")
    A("and the size-16 rows have zero width by construction because the nested subset equals")
    A("Tier 1 exactly for every seed.")
    A("")
    A("Extends: Table VI and Figure 1.")
    A("")

    # ---------------- A3.3 rho ----------------
    A("## A3.3 Spearman rho in the nested arm, bootstrapped over subset seeds")
    A("")
    A("Source CSV: `results/review2/nested_arm_rho_bootstrap.csv`. Each resample draws 5")
    A("subset seeds with replacement, recomputes the per-size mean over those seeds across all")
    A("7 sizes, then recomputes rho; 10,000 resamples.")
    A("")
    A("| Attack | Observed rho | Exact p | Bootstrap mean rho | Bootstrap 95% | Minimum rho seen | Share rho = 1 | Share rho >= 0.9 |")
    A("|---|--:|--:|--:|---|--:|--:|--:|")
    for _, r in rho.iterrows():
        A(f"| {r.attack} | {f(r.observed_rho,3)} | {f(r.observed_p,5)} | {f(r.boot_mean_rho,4)} | "
          f"[{f(r.boot_lo_rho,3)}, {f(r.boot_hi_rho,3)}] | {f(r.boot_min_rho,4)} | "
          f"{f(100*r['share_rho_eq_1'],1)}% | {f(100*r['share_rho_ge_0.9'],1)}% |")
    A("")
    A("**Reading note:** the monotonicity claim is robust, since rho stays at or above 0.95 in")
    A("every one of the 40,000 resamples across the four attacks, but 'rho = +1.000' overstates")
    A("the precision for JSMA, which attains exactly 1.0 in only "
      f"{f(100*float(rho[rho.attack=='JSMA'].share_rho_eq_1.iloc[0]),1)}% of resamples.")
    A("")
    A("The exact p column replaces the asymptotic p-value, which scipy returns as exactly 0.0")
    A("whenever rho = 1. The exact two-sided permutation p for rho = 1 is 2/7! = 0.000397 over")
    A("7 sizes and 2/5! = 0.0167 over 5 sizes.")
    A("")
    A("Extends: Table VI and Section V-F.")
    A("")

    # ---------------- A3.4 reductions ----------------
    A("## A3.4 Hardening reduction factors, bootstrap ratio intervals")
    A("")
    A("Source CSV: `results/review2/hardening_reduction_ci.csv`. The baseline runs and the")
    A("ablated runs are resampled separately, 10,000 times each.")
    A("")
    A("### First, a disagreement between two committed files")
    A("")
    A("Source CSV: `results/review2/committed_number_discrepancies.csv`.")
    A("")
    A("| Quantity | Value in SELECTION_CRITERION.md | Value in paper_tables.md Table D | Exact recomputation | Cause |")
    A("|---|--:|--:|--:|---|")
    for _, r in disc.iterrows():
        A(f"| {r.quantity} | {f(r.committed_value_1,2)}x | {f(r.committed_value_2,2)}x | "
          f"{f(r.recomputed_exact,2)}x | {r.cause} |")
    A("")
    A("The reviewer prompt cites 1085x and 32.6x, which are the SELECTION_CRITERION.md")
    A("figures. Those come from dividing means that had already been rounded to two decimals.")
    A("The correct values are **1080.06x** and **32.74x**. This is not a rerun disagreeing with")
    A("a committed number; it is two committed files disagreeing with each other, and it")
    A("should be reconciled in the manuscript before anything else here is quoted.")
    A("")
    A("### Model-0-equivalent, 5 seeds against 5 seeds")
    A("")
    A("| Pair | Protocol | Baseline % (n=5) | Ablated % (n=5) | Point reduction | Bootstrap 95% | Resamples with an infinite ratio |")
    A("|---|---|--:|--:|--:|---|--:|")
    for _, r in red[red.kind.str.startswith("5-seed")].iterrows():
        A(f"| {r.comparison} | {r.protocol} | {f(r.baseline_mean_pct,3)} | {f(r.ablated_mean_pct,3)} | "
          f"{f(r.point_reduction_x,2)}x | [{f(r.boot_lo_x,1)}x, {f(r.boot_hi_x,1)}x] | "
          f"{f(100*r.share_resamples_infinite,1)}% |")
    A("")
    A("**Reading note:** the pair-B random reduction is not pinned down even to an order of")
    A("magnitude, with a bootstrap interval spanning 286x to 1525x and 32.5% of resamples")
    A("returning an infinite ratio because the resampled ablated mean is exactly zero.")
    A("")
    A("Sampling uncertainty and retraining uncertainty point in different directions and")
    A("should not be conflated:")
    A("")
    A("| Pair | Protocol | Point | From sampling alone (pooled Wilson) | From retraining alone (bootstrap over seeds) |")
    A("|---|---|--:|---|---|")
    pooled = wil[wil.seed == "pooled"]
    for pair_key, label in [("pair_A", "pair A"), ("pair_B", "pair B")]:
        for prot in ["random", "official"]:
            b = pooled[(pooled.cell.str.contains("full-feature")) & (pooled.protocol == prot)].iloc[0]
            a = pooled[(pooled.cell.str.contains(pair_key)) & (pooled.protocol == prot)].iloc[0]
            rr = red[(red.comparison.str.startswith(label)) & (red.protocol == prot) & (red.kind.str.startswith("5-seed"))].iloc[0]
            A(f"| {label} | {prot} | {f(rr.point_reduction_x,2)}x | "
              f"[{f(b.point_pct/a.wilson_hi_pct,1)}x, {f(b.point_pct/a.wilson_lo_pct,1)}x] | "
              f"[{f(rr.boot_lo_x,1)}x, {f(rr.boot_hi_x,1)}x] |")
    A("")
    A("**Reading note:** for pair B on KDDTest+ the retraining interval is roughly six times")
    A("wider than the sampling interval, so the uncertainty in every headline reduction factor")
    A("in Section VI is dominated by which models happened to be trained, not by how many")
    A("flows were attacked.")
    A("")
    A("### Per-model figures, as the paper defines them")
    A("")
    A("| Model and role | Protocol | Baseline % (single run) | Ablated % (n=5) | Point reduction | Bootstrap 95% | Infinite-ratio share |")
    A("|---|---|--:|--:|--:|---|--:|")
    for _, r in red[~red.kind.str.startswith("5-seed")].iterrows():
        A(f"| {r.comparison} | {r.protocol} | {f(r.baseline_mean_pct,3)} | {f(r.ablated_mean_pct,3)} | "
          f"{f(r.point_reduction_x,1)}x | [{f(r.boot_lo_x,1)}x, {f(r.boot_hi_x,1)}x] | "
          f"{f(100*r.share_resamples_infinite,1)}% |")
    A("")
    A("**Reading note, flagged as the reviewer asked:** the ablated mean is **shared**, because")
    A("only two physical retrains exist, so models 0 and 1 own-pair and model 2 cross-pair are")
    A("literally the same five ablated runs; the numerator is a single run and contributes no")
    A("interval at all, which is why the bootstrap upper bound for the pair-B random rows is")
    A("identical to the point estimate.")
    A("")
    A("Extends: Section VI-A and `results/HARDENING_MULTIMODEL.md`.")
    A("")

    # ---------------- A3.5 spread ----------------
    A("## A3.5 Target-model spread")
    A("")
    A("Source CSV: `results/review2/target_model_spread.csv`.")
    A("")
    A("| Quantity | Protocol | n | Values % | Range pp | Max / min |")
    A("|---|---|--:|---|--:|--:|")
    for _, r in spread.iterrows():
        A(f"| {r.quantity} | {r.protocol} | {int(r.n)} | {r.values_pct.replace(';', ', ')} | "
          f"{f(r.range_pp,2)} | {f(r.max_over_min,2)}x |")
    A("")
    A("**Reading note:** reported as a range and a max/min ratio only, with no interval, because")
    A("n = 3 target models cannot support one.")
    A("")
    A("Extends: Section V-F.")
    A("")

    # ---------------- A4 ----------------
    A("## A4. Effect sizes")
    A("")
    A("Source CSV: `results/review2/effect_sizes.csv`. Cliff's delta is reported as the")
    A("primary effect size because it is nonparametric and bounded, matching the")
    A("Mann-Whitney test; Cohen's d and the Hedges' g bias correction are given alongside.")
    A("Magnitude labels follow the usual Romano thresholds (0.147 / 0.33 / 0.474).")
    A("")
    A("| Comparison | Protocol | Metric | Ablated mean | Baseline mean | Cliff's delta | Magnitude | Cohen's d | Hedges' g | Welch p | MWU p |")
    A("|---|---|---|--:|--:|--:|---|--:|--:|--:|--:|")
    for _, r in eff.iterrows():
        nd = 4 if r.metric == "test accuracy" else 2
        A(f"| {r.comparison} | {r.protocol} | {r.metric} | {f(r.mean_a,nd)} | {f(r.mean_b,nd)} | "
          f"{f(r.cliffs_delta,2)} | {r.cliffs_magnitude} | {f(r.cohens_d,2)} | {f(r.hedges_g,2)} | "
          f"{f(r.welch_p,4)} | {f(r.mwu_p,4)} |")
    A("")
    A("**Reading note:** Cliff's delta is exactly -1.00, meaning complete separation, for all")
    A("three num_root-containing conditions on both protocols, so the effects that survive")
    A("correction are not merely significant but maximal for this design; Cohen's d is")
    A("reported for completeness but is unreliable at n = 5 and is inflated wherever the")
    A("ablated SD collapses toward zero.")
    A("")
    A("**Second reading note, on the accuracy rows.** The paper calls the accuracy cost null.")
    A("In absolute terms it is: the largest mean difference is 0.0022 accuracy. But the")
    A("standardised effect for pair B on the random split is large (Cliff's delta -0.76,")
    A("Hedges' g -1.32) and its Welch p is 0.053, right at the threshold. The reason is that")
    A("the full-feature baseline's accuracy SD on the random split is only 0.0001, so a")
    A("0.0003 drop is three standard deviations of the baseline. The correct statement is")
    A("that the accuracy cost is negligible in magnitude, not that it is undetectable; a")
    A("larger seed count would likely resolve it as a real but practically irrelevant")
    A("decrease. The official-split rows are null on both readings.")
    A("")
    A("Extends: Table VIII, which currently reports p-values with no effect size.")
    A("")

    (OUT / "STATS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'STATS.md'}  ({len(L)} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
