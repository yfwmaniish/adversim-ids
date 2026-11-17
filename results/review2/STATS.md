# Round-2 review, Part A: statistics from existing data

Everything in this document is computed from CSV files already committed to this
repository. No model was retrained, no attack was regenerated, and no existing
results file was modified. The generating scripts are
`scripts/review2_part_a_stats.py` (computation) and
`scripts/review2_render_stats_md.py` (this document). The bootstrap RNG seed is
pinned at 20261117 and every bootstrap uses 10,000 resamples.

**Verification against committed values.** All 12 Table VIII comparisons were
recomputed from the per-seed CSVs and reproduce
`results/table_d_5seed_baseline_comparison.csv` exactly, to all 4 reported decimal
places, for both Welch p, Mann-Whitney p and the reduction factor. No committed
number is changed anywhere in this document.

**One inconsistency between two committed files was found.** It is recorded in
`results/review2/committed_number_discrepancies.csv` and in section A3.4 below.

## A1. Inventory of every statistical comparison in the paper

Source CSV: `results/review2/test_inventory.csv` (65 rows).

The comparisons fall into four groups. Only the first group is used in the paper to
support a significance claim; the rest are inventoried because the reviewer asked for
a complete list, and two of them turn out to matter.

| Group | What it is | Comparisons | Test used in the paper |
|---|---|--:|---|
| 1 | Table VIII ablate-vs-baseline, JSMA conditional ASR, n=5 vs n=5 | 24 | Welch t and Mann-Whitney U |
| 2 | Accuracy 'no cost' claims, n=5 vs n=5 | 8 | **none performed in the paper** |
| 3 | Spearman rank correlations (monotonicity, and mass vs reduction) | 30 | rho reported, p mostly not reported |
| 4 | Target-model spread and per-model reduction factors | 3 | **none performed, descriptive only** |

Group 1 is the six Table VIII conditions on each of the two protocols, each tested
two ways, so 6 x 2 x 2 = 24 inventory rows for 12 distinct comparisons. The reviewer's
list named five of the six conditions; `num_root + logged_in` (pair A) is the sixth and
is included throughout.

**Reading note:** two claims the paper states as settled rest on no test at all, the
accuracy null (group 2) and the per-model reduction factors (group 4); both are tested
or bounded for the first time below.

## A2. Multiple-comparison correction

Source CSV: `results/review2/multiplicity_correction.csv`.

**Families, stated explicitly.** Holm-Bonferroni is applied separately within each
test type, because Welch and Mann-Whitney are two tests of the same 12 comparisons and
pooling them into one family would count every comparison twice.

- **Family A (within one protocol):** the 6 Table VIII conditions on that protocol, m = 6.
- **Family B (whole paper):** all 12 Table VIII comparisons, m = 12.
- **Family C (sensitivity):** family B plus the 4 accuracy nulls, m = 16.

Benjamini-Hochberg q-values are reported alongside as the requested sensitivity check.

### Family A, random split (m = 6)

| Comparison | Protocol | Test | Raw p | Holm p | BH q | Raw < .05 | Holm < .05 | Status |
|---|---|---|--:|--:|--:|:-:|:-:|---|
| num_root alone | random | Welch t | 0.0219 | 0.1118 | 0.0482 | yes | no | LOST under Holm |
| num_access_files alone | random | Welch t | 0.0539 | 0.1618 | 0.0809 | no | no | was never significant |
| logged_in alone | random | Welch t | 0.3777 | 0.5945 | 0.3777 | no | no | was never significant |
| no num_root (naf+logged_in) | random | Welch t | 0.2972 | 0.5945 | 0.3567 | no | no | was never significant |
| pair A (num_root+logged_in) | random | Welch t | 0.0241 | 0.1118 | 0.0482 | yes | no | LOST under Holm |
| pair B (num_root+num_access_files) | random | Welch t | 0.0186 | 0.1118 | 0.0482 | yes | no | LOST under Holm |
| num_root alone | random | Mann-Whitney U | 0.0079 | 0.0476 | 0.0194 | yes | yes | survives |
| num_access_files alone | random | Mann-Whitney U | 0.0317 | 0.0952 | 0.0476 | yes | no | LOST under Holm |
| logged_in alone | random | Mann-Whitney U | 0.4206 | 0.6190 | 0.4206 | no | no | was never significant |
| no num_root (naf+logged_in) | random | Mann-Whitney U | 0.3095 | 0.6190 | 0.3714 | no | no | was never significant |
| pair A (num_root+logged_in) | random | Mann-Whitney U | 0.0079 | 0.0476 | 0.0194 | yes | yes | survives |
| pair B (num_root+num_access_files) | random | Mann-Whitney U | 0.0097 | 0.0476 | 0.0194 | yes | yes | survives |

### Family A, KDDTest+ (m = 6)

| Comparison | Protocol | Test | Raw p | Holm p | BH q | Raw < .05 | Holm < .05 | Status |
|---|---|---|--:|--:|--:|:-:|:-:|---|
| num_root alone | official | Welch t | 0.0047 | 0.0193 | 0.0093 | yes | yes | survives |
| num_access_files alone | official | Welch t | 0.2464 | 0.4929 | 0.2957 | no | no | was never significant |
| logged_in alone | official | Welch t | 0.6241 | 0.6241 | 0.6241 | no | no | was never significant |
| no num_root (naf+logged_in) | official | Welch t | 0.0398 | 0.1193 | 0.0597 | yes | no | LOST under Holm |
| pair A (num_root+logged_in) | official | Welch t | 0.0037 | 0.0193 | 0.0093 | yes | yes | survives |
| pair B (num_root+num_access_files) | official | Welch t | 0.0032 | 0.0193 | 0.0093 | yes | yes | survives |
| num_root alone | official | Mann-Whitney U | 0.0079 | 0.0476 | 0.0238 | yes | yes | survives |
| num_access_files alone | official | Mann-Whitney U | 0.3095 | 0.6190 | 0.3714 | no | no | was never significant |
| logged_in alone | official | Mann-Whitney U | 0.5476 | 0.6190 | 0.5476 | no | no | was never significant |
| no num_root (naf+logged_in) | official | Mann-Whitney U | 0.0317 | 0.0952 | 0.0476 | yes | no | LOST under Holm |
| pair A (num_root+logged_in) | official | Mann-Whitney U | 0.0079 | 0.0476 | 0.0238 | yes | yes | survives |
| pair B (num_root+num_access_files) | official | Mann-Whitney U | 0.0119 | 0.0477 | 0.0239 | yes | yes | survives |

### Family B, whole paper (m = 12)

| Comparison | Protocol | Test | Raw p | Holm p | BH q | Raw < .05 | Holm < .05 | Status |
|---|---|---|--:|--:|--:|:-:|:-:|---|
| num_root alone | random | Welch t | 0.0219 | 0.1755 | 0.0482 | yes | no | LOST under Holm |
| num_access_files alone | random | Welch t | 0.0539 | 0.2697 | 0.0809 | no | no | was never significant |
| logged_in alone | random | Welch t | 0.3777 | 0.9858 | 0.4120 | no | no | was never significant |
| no num_root (naf+logged_in) | random | Welch t | 0.2972 | 0.9858 | 0.3567 | no | no | was never significant |
| pair A (num_root+logged_in) | random | Welch t | 0.0241 | 0.1755 | 0.0482 | yes | no | LOST under Holm |
| pair B (num_root+num_access_files) | random | Welch t | 0.0186 | 0.1678 | 0.0482 | yes | no | LOST under Holm |
| num_root alone | official | Welch t | 0.0047 | 0.0466 | 0.0186 | yes | yes | survives |
| num_access_files alone | official | Welch t | 0.2464 | 0.9858 | 0.3286 | no | no | was never significant |
| logged_in alone | official | Welch t | 0.6241 | 0.9858 | 0.6241 | no | no | was never significant |
| no num_root (naf+logged_in) | official | Welch t | 0.0398 | 0.2386 | 0.0682 | yes | no | LOST under Holm |
| pair A (num_root+logged_in) | official | Welch t | 0.0037 | 0.0404 | 0.0186 | yes | yes | survives |
| pair B (num_root+num_access_files) | official | Welch t | 0.0032 | 0.0386 | 0.0186 | yes | yes | survives |
| num_root alone | random | Mann-Whitney U | 0.0079 | 0.0952 | 0.0233 | yes | no | LOST under Holm |
| num_access_files alone | random | Mann-Whitney U | 0.0317 | 0.1905 | 0.0476 | yes | no | LOST under Holm |
| logged_in alone | random | Mann-Whitney U | 0.4206 | 1.0000 | 0.4589 | no | no | was never significant |
| no num_root (naf+logged_in) | random | Mann-Whitney U | 0.3095 | 1.0000 | 0.3714 | no | no | was never significant |
| pair A (num_root+logged_in) | random | Mann-Whitney U | 0.0079 | 0.0952 | 0.0233 | yes | no | LOST under Holm |
| pair B (num_root+num_access_files) | random | Mann-Whitney U | 0.0097 | 0.0952 | 0.0233 | yes | no | LOST under Holm |
| num_root alone | official | Mann-Whitney U | 0.0079 | 0.0952 | 0.0233 | yes | no | LOST under Holm |
| num_access_files alone | official | Mann-Whitney U | 0.3095 | 1.0000 | 0.3714 | no | no | was never significant |
| logged_in alone | official | Mann-Whitney U | 0.5476 | 1.0000 | 0.5476 | no | no | was never significant |
| no num_root (naf+logged_in) | official | Mann-Whitney U | 0.0317 | 0.1905 | 0.0476 | yes | no | LOST under Holm |
| pair A (num_root+logged_in) | official | Mann-Whitney U | 0.0079 | 0.0952 | 0.0233 | yes | no | LOST under Holm |
| pair B (num_root+num_access_files) | official | Mann-Whitney U | 0.0119 | 0.0952 | 0.0239 | yes | no | LOST under Holm |

### What changes status

| Family | Test | Entries significant at raw p < .05 | Still significant after Holm | Lost |
|---|---|--:|--:|--:|
| A | Welch t | 7 | 3 | 4 |
| A | Mann-Whitney U | 8 | 6 | 2 |
| B | Welch t | 7 | 3 | 4 |
| B | Mann-Whitney U | 8 | 0 | 8 |
| C | Welch t | 7 | 0 | 7 |
| C | Mann-Whitney U | 8 | 0 | 8 |

**The specific entries that change status:**

Under Family A (within protocol, the most lenient family that still corrects anything):

- no num_root (naf+logged_in) | official | Mann-Whitney U
- no num_root (naf+logged_in) | official | Welch t
- num_access_files alone | random | Mann-Whitney U
- num_root alone | random | Welch t
- pair A (num_root+logged_in) | random | Welch t
- pair B (num_root+num_access_files) | random | Welch t

**Reading note:** on the random split every Welch result in Table VIII loses
significance under Holm even within a single protocol, while on KDDTest+ the three
num_root-containing conditions survive; Benjamini-Hochberg is more forgiving and keeps
the random-split trio at q = 0.048, just inside 0.05.

### A structural limit that must be stated with any Holm correction here

With n = 5 against n = 5 and no ties, the smallest two-sided Mann-Whitney p-value that
can exist is 2 / C(10,5) = 2/252 = 0.00794. That floor is reached by four of the twelve
comparisons, which is why so many of them share the identical p = 0.0079.
Holm multiplies the smallest p in a family of m by m, so:

- m = 6: best possible Holm-adjusted p = 6 x 0.00794 = 0.0476, which just clears 0.05.
- m = 12: best possible Holm-adjusted p = 12 x 0.00794 = 0.0952, which cannot clear 0.05.

**No Mann-Whitney result in this design can survive a paper-wide Holm correction, no
matter how large the true effect is.** That is a property of the sample size, not of
the data. Any paper-wide Holm correction therefore has to rest on the Welch column, or
the design needs more than 5 seeds per arm.

## A3.1 Per-cell ASR, Wilson 95% intervals

Source CSV: `results/review2/wilson_per_cell_asr.csv`.

Success counts were recovered exactly from the committed CSVs: `asr x n` and
`asr_conditional x n_detected_pre_attack` are integral in every row of every hardening
file, so no rounding is introduced. The MLP cells use 1,000 attacked flows and the RF
cells 300, as the paper specifies; the conditional denominator is
`n_detected_pre_attack`, which is smaller.

Pooling the five seeds of each condition gives the sample-level precision of that
condition. This is a legitimate bound on sampling error only; the five seeds are five
different models, so pooling does not describe retraining variance.

| Condition | Protocol | Successes | Trials | Conditional ASR % | Wilson 95% |
|---|---|--:|--:|--:|---|
| full-feature baseline (JSMA) | random | 1079 | 4974 | 21.693 | [20.569, 22.860] |
| full-feature baseline (JSMA) | official | 1160 | 3488 | 33.257 | [31.713, 34.838] |
| single_num_root | random | 55 | 4972 | 1.106 | [0.851, 1.437] |
| single_num_root | official | 135 | 3476 | 3.884 | [3.291, 4.579] |
| single_num_access_files | random | 327 | 4978 | 6.569 | [5.914, 7.291] |
| single_num_access_files | official | 884 | 3479 | 25.410 | [23.991, 26.883] |
| single_logged_in | random | 1621 | 4976 | 32.576 | [31.288, 33.892] |
| single_logged_in | official | 1012 | 3458 | 29.265 | [27.773, 30.804] |
| nopair_num_access_files_logged_in | random | 700 | 4967 | 14.093 | [13.153, 15.088] |
| nopair_num_access_files_logged_in | official | 625 | 3472 | 18.001 | [16.759, 19.314] |
| pair_A_num_root_logged_in | random | 84 | 4973 | 1.689 | [1.366, 2.086] |
| pair_A_num_root_logged_in | official | 57 | 3451 | 1.652 | [1.277, 2.134] |
| pair_B_num_root_num_access_files | random | 1 | 4979 | 0.020 | [0.004, 0.114] |
| pair_B_num_root_num_access_files | official | 35 | 3488 | 1.003 | [0.722, 1.392] |

The single most informative per-seed cell, because the headline reduction factor turns
on it entirely:

| Cell | Protocol | Seed | Successes / trials | Point % | Wilson 95% |
|---|---|--:|---|--:|---|
| pair B ablated | random | 0 | 0 / 995 | 0.000 | [0.000, 0.385] |
| pair B ablated | random | 1 | 0 / 997 | 0.000 | [0.000, 0.384] |
| pair B ablated | random | 2 | 1 / 996 | 0.100 | [0.018, 0.567] |
| pair B ablated | random | 3 | 0 / 996 | 0.000 | [0.000, 0.384] |
| pair B ablated | random | 4 | 0 / 995 | 0.000 | [0.000, 0.385] |

**Reading note:** four of the five pair-B random seeds produced exactly zero successes,
so the entire 1080x headline rests on a single successful flow out of 4,979 attacked;
the Wilson upper bound on a 0/995 cell is 0.385%, which alone caps the per-seed
reduction at about 56x.

Extends: the paper's Table II, Table V, Table VI, Table VII and Table VIII, all of
which currently report a point ASR per cell with no sampling interval.

## A3.2 Nested-arm ASR by size and attack, bootstrap and t intervals

Source CSV: `results/review2/nested_arm_intervals.csv`. Resampling unit is the
**subset-draw seed**, n = 5, 10,000 resamples, percentile interval. The t-interval is
given alongside for comparison, as requested.

| Attack | Size | Mean cond. ASR % | SD pp | Bootstrap 95% | t 95% |
|---|--:|--:|--:|---|---|
| FGSM | 4 | 2.13 | 1.71 | [0.76, 3.50] | [0.01, 4.25] |
| FGSM | 8 | 3.34 | 1.04 | [2.53, 4.14] | [2.04, 4.63] |
| FGSM | 12 | 4.08 | 0.84 | [3.44, 4.72] | [3.03, 5.13] |
| FGSM | 16 | 5.23 | 0.00 | [5.23, 5.23] | [5.23, 5.23] |
| FGSM | 24 | 6.05 | 0.22 | [5.87, 6.21] | [5.78, 6.32] |
| FGSM | 32 | 7.06 | 0.75 | [6.53, 7.70] | [6.12, 7.99] |
| FGSM | 48 | 13.79 | 2.63 | [12.04, 16.12] | [10.53, 17.05] |
| PGD | 4 | 1.83 | 1.82 | [0.38, 3.28] | [-0.42, 4.08] |
| PGD | 8 | 3.12 | 1.14 | [2.21, 4.02] | [1.70, 4.54] |
| PGD | 12 | 3.86 | 0.88 | [3.18, 4.54] | [2.77, 4.95] |
| PGD | 16 | 4.72 | 0.00 | [4.72, 4.72] | [4.72, 4.72] |
| PGD | 24 | 5.27 | 0.20 | [5.13, 5.43] | [5.02, 5.51] |
| PGD | 32 | 5.87 | 0.35 | [5.61, 6.15] | [5.44, 6.30] |
| PGD | 48 | 8.08 | 2.24 | [6.73, 10.11] | [5.29, 10.87] |
| JSMA | 4 | 1.57 | 2.15 | [0.00, 3.14] | [-1.10, 4.23] |
| JSMA | 8 | 4.50 | 6.01 | [0.78, 9.59] | [-2.96, 11.97] |
| JSMA | 12 | 6.85 | 7.47 | [1.03, 12.68] | [-2.42, 16.13] |
| JSMA | 16 | 14.87 | 0.00 | [14.87, 14.87] | [14.87, 14.87] |
| JSMA | 24 | 15.36 | 0.27 | [15.12, 15.48] | [15.02, 15.69] |
| JSMA | 32 | 19.64 | 9.30 | [15.48, 27.96] | [8.09, 31.19] |
| JSMA | 48 | 28.96 | 11.77 | [19.96, 37.97] | [14.35, 43.58] |
| NES | 4 | 4.16 | 1.12 | [3.32, 5.00] | [2.77, 5.55] |
| NES | 8 | 5.03 | 0.95 | [4.20, 5.71] | [3.85, 6.20] |
| NES | 12 | 5.61 | 0.51 | [5.23, 6.01] | [4.97, 6.25] |
| NES | 16 | 6.27 | 0.06 | [6.23, 6.31] | [6.20, 6.34] |
| NES | 24 | 6.41 | 0.04 | [6.37, 6.43] | [6.36, 6.47] |
| NES | 32 | 6.47 | 0.09 | [6.43, 6.55] | [6.36, 6.58] |
| NES | 48 | 6.67 | 0.06 | [6.63, 6.71] | [6.61, 6.74] |

**Reading note:** n = 5, so these are wide, and the t-interval is actively wrong for
4 of the 28 cells because it puts the lower bound below zero on a
quantity that is a proportion; the bootstrap percentile interval should be preferred,
and the size-16 rows have zero width by construction because the nested subset equals
Tier 1 exactly for every seed.

Extends: Table VI and Figure 1.

## A3.3 Spearman rho in the nested arm, bootstrapped over subset seeds

Source CSV: `results/review2/nested_arm_rho_bootstrap.csv`. Each resample draws 5
subset seeds with replacement, recomputes the per-size mean over those seeds across all
7 sizes, then recomputes rho; 10,000 resamples.

| Attack | Observed rho | Exact p | Bootstrap mean rho | Bootstrap 95% | Minimum rho seen | Share rho = 1 | Share rho >= 0.9 |
|---|--:|--:|--:|---|--:|--:|--:|
| FGSM | 1.000 | 0.00040 | 1.0000 | [1.000, 1.000] | 0.9910 | 100.0% | 100.0% |
| PGD | 1.000 | 0.00040 | 0.9999 | [1.000, 1.000] | 0.9910 | 99.0% | 100.0% |
| JSMA | 1.000 | 0.00040 | 0.9963 | [0.991, 1.000] | 0.9543 | 59.7% | 100.0% |
| NES | 1.000 | 0.00040 | 0.9993 | [0.991, 1.000] | 0.9910 | 92.4% | 100.0% |

**Reading note:** the monotonicity claim is robust, since rho stays at or above 0.95 in
every one of the 40,000 resamples across the four attacks, but 'rho = +1.000' overstates
the precision for JSMA, which attains exactly 1.0 in only 59.7% of resamples.

The exact p column replaces the asymptotic p-value, which scipy returns as exactly 0.0
whenever rho = 1. The exact two-sided permutation p for rho = 1 is 2/7! = 0.000397 over
7 sizes and 2/5! = 0.0167 over 5 sizes.

Extends: Table VI and Section V-F.

## A3.4 Hardening reduction factors, bootstrap ratio intervals

Source CSV: `results/review2/hardening_reduction_ci.csv`. The baseline runs and the
ablated runs are resampled separately, 10,000 times each.

### First, a disagreement between two committed files

Source CSV: `results/review2/committed_number_discrepancies.csv`.

| Quantity | Value in SELECTION_CRITERION.md | Value in paper_tables.md Table D | Exact recomputation | Cause |
|---|--:|--:|--:|---|
| pair B 5-seed-vs-5-seed reduction, random | 1084.50x | 1080.06x | 1080.06x | SELECTION_CRITERION.md divides the ROUNDED means (21.69 / 0.02); Table D divides the unrounded means |
| pair B 5-seed-vs-5-seed reduction, official | 32.60x | 32.74x | 32.74x | SELECTION_CRITERION.md divides the ROUNDED means (33.24 / 1.02); Table D divides the unrounded means |

The reviewer prompt cites 1085x and 32.6x, which are the SELECTION_CRITERION.md
figures. Those come from dividing means that had already been rounded to two decimals.
The correct values are **1080.06x** and **32.74x**. This is not a rerun disagreeing with
a committed number; it is two committed files disagreeing with each other, and it
should be reconciled in the manuscript before anything else here is quoted.

### Model-0-equivalent, 5 seeds against 5 seeds

| Pair | Protocol | Baseline % (n=5) | Ablated % (n=5) | Point reduction | Bootstrap 95% | Resamples with an infinite ratio |
|---|---|--:|--:|--:|---|--:|
| pair A (num_root+logged_in) | random | 21.688 | 1.689 | 12.84x | [7.2x, 20.0x] | 0.0% |
| pair B (num_root+num_access_files) | random | 21.688 | 0.020 | 1080.06x | [286.2x, 1525.5x] | 32.5% |
| pair A (num_root+logged_in) | official | 33.237 | 1.647 | 20.18x | [14.0x, 28.8x] | 0.0% |
| pair B (num_root+num_access_files) | official | 33.237 | 1.015 | 32.74x | [14.1x, 191.3x] | 0.0% |

**Reading note:** the pair-B random reduction is not pinned down even to an order of
magnitude, with a bootstrap interval spanning 286x to 1525x and 32.5% of resamples
returning an infinite ratio because the resampled ablated mean is exactly zero.

Sampling uncertainty and retraining uncertainty point in different directions and
should not be conflated:

| Pair | Protocol | Point | From sampling alone (pooled Wilson) | From retraining alone (bootstrap over seeds) |
|---|---|--:|---|---|
| pair A | random | 12.84x | [10.4x, 15.9x] | [7.2x, 20.0x] |
| pair A | official | 20.18x | [15.6x, 26.0x] | [14.0x, 28.8x] |
| pair B | random | 1080.06x | [190.8x, 6118.5x] | [286.2x, 1525.5x] |
| pair B | official | 32.74x | [23.9x, 46.0x] | [14.1x, 191.3x] |

**Reading note:** for pair B on KDDTest+ the retraining interval is roughly six times
wider than the sampling interval, so the uncertainty in every headline reduction factor
in Section VI is dominated by which models happened to be trained, not by how many
flows were attacked.

### Per-model figures, as the paper defines them

| Model and role | Protocol | Baseline % (single run) | Ablated % (n=5) | Point reduction | Bootstrap 95% | Infinite-ratio share |
|---|---|--:|--:|--:|---|--:|
| model 0 own-pair (pair_A_num_root_logged_in) | random | 14.874 | 1.689 | 8.8x | [7.4x, 10.6x] | 0.0% |
| model 0 cross-pair (pair_B_num_root_num_access_files) | random | 14.874 | 0.020 | 740.7x | [246.9x, 740.7x] | 32.8% |
| model 1 own-pair (pair_A_num_root_logged_in) | random | 26.512 | 1.689 | 15.7x | [13.2x, 18.8x] | 0.0% |
| model 1 cross-pair (pair_B_num_root_num_access_files) | random | 26.512 | 0.020 | 1320.3x | [440.1x, 1320.3x] | 33.3% |
| model 2 own-pair (pair_B_num_root_num_access_files) | random | 40.822 | 0.020 | 2033.0x | [677.7x, 2033.0x] | 33.2% |
| model 2 cross-pair (pair_A_num_root_logged_in) | random | 40.822 | 1.689 | 24.2x | [20.3x, 29.0x] | 0.0% |
| model 0 own-pair (pair_A_num_root_logged_in) | official | 24.344 | 1.647 | 14.8x | [12.1x, 19.0x] | 0.0% |
| model 0 cross-pair (pair_B_num_root_num_access_files) | official | 24.344 | 1.015 | 24.0x | [10.7x, 142.0x] | 0.0% |
| model 1 own-pair (pair_A_num_root_logged_in) | official | 48.063 | 1.647 | 29.2x | [23.9x, 37.4x] | 0.0% |
| model 1 cross-pair (pair_B_num_root_num_access_files) | official | 48.063 | 1.015 | 47.3x | [21.1x, 280.4x] | 0.0% |
| model 2 own-pair (pair_B_num_root_num_access_files) | official | 41.954 | 1.015 | 41.3x | [18.5x, 244.8x] | 0.0% |
| model 2 cross-pair (pair_A_num_root_logged_in) | official | 41.954 | 1.647 | 25.5x | [20.9x, 32.7x] | 0.0% |

**Reading note, flagged as the reviewer asked:** the ablated mean is **shared**, because
only two physical retrains exist, so models 0 and 1 own-pair and model 2 cross-pair are
literally the same five ablated runs; the numerator is a single run and contributes no
interval at all, which is why the bootstrap upper bound for the pair-B random rows is
identical to the point estimate.

Extends: Section VI-A and `results/HARDENING_MULTIMODEL.md`.

## A3.5 Target-model spread

Source CSV: `results/review2/target_model_spread.csv`.

| Quantity | Protocol | n | Values % | Range pp | Max / min |
|---|---|--:|---|--:|--:|
| JSMA conditional ASR, nested size 16, 3 target models | random | 3 | 14.87, 26.51, 40.82 | 25.95 | 2.74x |
| JSMA conditional ASR, full-feature, 5 training seeds | random | 5 | 14.87, 26.51, 40.82, 18.49, 7.74 | 33.08 | 5.28x |
| JSMA conditional ASR, full-feature, 5 training seeds | official | 5 | 24.34, 48.06, 41.95, 20.55, 31.28 | 27.52 | 2.34x |

**Reading note:** reported as a range and a max/min ratio only, with no interval, because
n = 3 target models cannot support one.

Extends: Section V-F.

## A4. Effect sizes

Source CSV: `results/review2/effect_sizes.csv`. Cliff's delta is reported as the
primary effect size because it is nonparametric and bounded, matching the
Mann-Whitney test; Cohen's d and the Hedges' g bias correction are given alongside.
Magnitude labels follow the usual Romano thresholds (0.147 / 0.33 / 0.474).

| Comparison | Protocol | Metric | Ablated mean | Baseline mean | Cliff's delta | Magnitude | Cohen's d | Hedges' g | Welch p | MWU p |
|---|---|---|--:|--:|--:|---|--:|--:|--:|--:|
| num_root alone | random | JSMA conditional ASR (%) | 1.11 | 21.69 | -1.00 | large | -2.30 | -2.08 | 0.0219 | 0.0079 |
| num_access_files alone | random | JSMA conditional ASR (%) | 6.57 | 21.69 | -0.84 | large | -1.64 | -1.48 | 0.0539 | 0.0317 |
| logged_in alone | random | JSMA conditional ASR (%) | 32.60 | 21.69 | 0.36 | medium | 0.60 | 0.54 | 0.3777 | 0.4206 |
| no num_root (naf+logged_in) | random | JSMA conditional ASR (%) | 14.09 | 21.69 | -0.44 | medium | -0.71 | -0.64 | 0.2972 | 0.3095 |
| pair A (num_root+logged_in) | random | JSMA conditional ASR (%) | 1.69 | 21.69 | -1.00 | large | -2.23 | -2.02 | 0.0241 | 0.0079 |
| pair B (num_root+num_access_files) | random | JSMA conditional ASR (%) | 0.02 | 21.69 | -1.00 | large | -2.42 | -2.19 | 0.0186 | 0.0097 |
| num_root alone | official | JSMA conditional ASR (%) | 3.89 | 33.24 | -1.00 | large | -3.56 | -3.21 | 0.0047 | 0.0079 |
| num_access_files alone | official | JSMA conditional ASR (%) | 25.41 | 33.24 | -0.44 | medium | -0.80 | -0.72 | 0.2464 | 0.3095 |
| logged_in alone | official | JSMA conditional ASR (%) | 29.29 | 33.24 | -0.28 | small | -0.32 | -0.29 | 0.6241 | 0.5476 |
| no num_root (naf+logged_in) | official | JSMA conditional ASR (%) | 18.02 | 33.24 | -0.84 | large | -1.72 | -1.56 | 0.0398 | 0.0317 |
| pair A (num_root+logged_in) | official | JSMA conditional ASR (%) | 1.65 | 33.24 | -1.00 | large | -3.84 | -3.47 | 0.0037 | 0.0079 |
| pair B (num_root+num_access_files) | official | JSMA conditional ASR (%) | 1.02 | 33.24 | -1.00 | large | -3.90 | -3.52 | 0.0032 | 0.0119 |
| accuracy: pair_A_num_root_logged_in vs full-feature | random | test accuracy | 0.9954 | 0.9955 | -0.36 | medium | -0.60 | -0.54 | 0.3846 | 0.4206 |
| accuracy: pair_A_num_root_logged_in vs full-feature | official | test accuracy | 0.8058 | 0.8080 | -0.20 | small | -0.39 | -0.35 | 0.5611 | 0.6905 |
| accuracy: pair_B_num_root_num_access_files vs full-feature | random | test accuracy | 0.9952 | 0.9955 | -0.76 | large | -1.46 | -1.32 | 0.0534 | 0.0593 |
| accuracy: pair_B_num_root_num_access_files vs full-feature | official | test accuracy | 0.8096 | 0.8080 | 0.12 | negligible | 0.27 | 0.24 | 0.6838 | 0.8413 |

**Reading note:** Cliff's delta is exactly -1.00, meaning complete separation, for all
three num_root-containing conditions on both protocols, so the effects that survive
correction are not merely significant but maximal for this design; Cohen's d is
reported for completeness but is unreliable at n = 5 and is inflated wherever the
ablated SD collapses toward zero.

**Second reading note, on the accuracy rows.** The paper calls the accuracy cost null.
In absolute terms it is: the largest mean difference is 0.0022 accuracy. But the
standardised effect for pair B on the random split is large (Cliff's delta -0.76,
Hedges' g -1.32) and its Welch p is 0.053, right at the threshold. The reason is that
the full-feature baseline's accuracy SD on the random split is only 0.0001, so a
0.0003 drop is three standard deviations of the baseline. The correct statement is
that the accuracy cost is negligible in magnitude, not that it is undetectable; a
larger seed count would likely resolve it as a real but practically irrelevant
decrease. The official-split rows are null on both readings.

Extends: Table VIII, which currently reports p-values with no effect size.

