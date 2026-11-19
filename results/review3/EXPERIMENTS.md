# Round 3: replication on CICIDS2017 and Random Forest

Every table is rendered from a CSV in this directory by
`scripts/review3_render_experiments_md.py`. No number is typed by hand.
The analysis plan was fixed and committed before any measurement: see
`PLAN.md`, including Amendment 1 for the one approved deviation. Platform,
library versions, BLAS backends and thread counts are in `ENV.md`.

**Standing caveat.** Round 2 established that committed checkpoints do not
reproduce across machines. Every comparison here is between arms trained on
this machine in the same run, never against a committed single checkpoint.

## C0: tier assignment and dataset provenance

Source CSVs: `c0_cicids_shape.csv`, `c0_cicids_tier_assignment.csv`,
`c0_cicids_class_distribution.csv`, `c0_dataset_provenance.csv`.

| Quantity | Value |
|---|--:|
| train rows | 1,679,980 |
| test rows | 419,996 |
| features | 82 |
| Tier 1 / 2 / 3 | 22 / 16 / 44 |
| train attack ratio | 0.24639 |
| test attack ratio | 0.24639 |

The paper-2 tier assignment was used unchanged and verified against the
loader's own processed feature names before any measurement: every Tier 1
and Tier 2 name matches a modelling column exactly, the tiers do not
overlap, 22 + 16 + 44 = 82, and **Tier 1 is identical to the loader's**
**mutable mask**, which is what makes the sweep's low end the paper's
unmodified constraint mask by construction rather than by assertion.

## C1: baseline target-model distribution

Source CSVs: `c1_baseline_{dataset}.csv`, `c1_baseline_summary_{dataset}.csv`,
`c1_rf_1000flow_validation.csv`.

Ten MLP and ten Random Forest targets per dataset. The attack seed is fixed
at 0 for NES, so the spread reported here is model-to-model only. Per
PLAN.md Amendment 1 the RF arm attacks 200 flows, a strict subset of the MLP
arm's 1,000, so RF intervals are about 2.2x wider and the two arms are not
comparable on precision.

### nslkdd

| Target | n | Metric | Mean | SD | Min | Max | Max/Min |
|---|--:|---|--:|--:|--:|--:|--:|
| mlp | 10 | accuracy | 0.99542 | 0.00027 | 0.99492 | 0.99567 | 1.00x |
| mlp | 10 | F1 | 0.99508 | 0.00029 | 0.99454 | 0.99535 | 1.00x |
| mlp | 10 | FPR | 0.00392 | 0.00082 | 0.00282 | 0.00512 | 1.82x |
| mlp | 10 | NES conditional ASR | 0.05893 | 0.00284 | 0.05321 | 0.06231 | 1.17x |
| mlp | 10 | JSMA conditional ASR | 0.19230 | 0.07475 | 0.07940 | 0.31124 | 3.92x |
| rf | 10 | accuracy | 0.99789 | 0.00009 | 0.99774 | 0.99798 | 1.00x |
| rf | 10 | F1 | 0.99773 | 0.00009 | 0.99757 | 0.99782 | 1.00x |
| rf | 10 | FPR | 0.00108 | 0.00010 | 0.00097 | 0.00126 | 1.31x |
| rf | 10 | NES conditional ASR | 0.02500 | 0.00408 | 0.01500 | 0.03000 | 2.00x |

Zero-perturbation floor: 0.000 on every model, as required (a no-op attack must score exactly 0).

### cicids

| Target | n | Metric | Mean | SD | Min | Max | Max/Min |
|---|--:|---|--:|--:|--:|--:|--:|
| mlp | 10 | accuracy | 0.99916 | 0.00037 | 0.99829 | 0.99964 | 1.00x |
| mlp | 10 | F1 | 0.99830 | 0.00076 | 0.99653 | 0.99926 | 1.00x |
| mlp | 10 | FPR | 0.00048 | 0.00020 | 0.00017 | 0.00070 | 4.17x |
| mlp | 10 | NES conditional ASR | 0.98118 | 0.00722 | 0.96396 | 0.99100 | 1.03x |
| mlp | 10 | JSMA conditional ASR | 0.27871 | 0.07897 | 0.17700 | 0.43487 | 2.46x |
| rf | 10 | accuracy | 0.99990 | 0.00000 | 0.99990 | 0.99990 | 1.00x |
| rf | 10 | F1 | 0.99980 | 0.00000 | 0.99980 | 0.99981 | 1.00x |
| rf | 10 | FPR | 0.00004 | 0.00000 | 0.00003 | 0.00004 | 1.09x |
| rf | 10 | NES conditional ASR | 0.99600 | 0.00316 | 0.99000 | 1.00000 | 1.01x |

Zero-perturbation floor: 0.000 on every model, as required (a no-op attack must score exactly 0).

**Reading note, and the most consequential number in C1.** On NSL-KDD the
ten MLPs are indistinguishable on accuracy and on the dense attack, yet
differ by nearly fourfold on the sparse one. A per-model JSMA figure is
therefore a draw from a wide distribution, not a property of the
architecture and data. This is the mechanism behind round 2's
reproduction failure, and it is why every reduction factor in this round
divides ten-seed means rather than single runs.

Cross-check on Amendment 1: two CICIDS forests measured at both sample
sizes.

| Forest | NES conditional ASR at 1,000 flows |
|---|--:|
| seed 0 | 99.50% |
| seed 1 | 98.70% |

## C2: nested ratio sweep on CICIDS2017, MLP target

Source CSVs: `c2_sweep_nested.csv`, `c2_sweep_model0arms.csv`,
`c2_cells_summary.csv`, `c2_rho.csv`, `c2_saturation.csv`,
`c2_monotonicity.csv`, `c2_composition.csv`, `c2_tier_retention.csv`,
`c2_claimA_verdict.csv`.

Mean conditional ASR by nested size, 5 subset seeds x 3 target models:

| size | FGSM | PGD | NES | JSMA | Tier 1 retention |
|--:|--:|--:|--:|--:|--:|
| 4 | 27.56 | 15.44 | 76.84 | 0.77 | 1.00 |
| 8 | 82.99 | 85.21 | 96.60 | 6.30 | 1.00 |
| 12 | 97.11 | 98.47 | 97.31 | 10.29 | 1.00 |
| 16 | 99.21 | 99.51 | 97.59 | 15.06 | 1.00 |
| 22 | 99.63 | 99.63 | 97.87 | 23.84 | 1.00 |
| 30 | 99.63 | 99.63 | 97.98 | 30.55 | 0.73 |
| 38 | 99.63 | 99.63 | 98.03 | 35.35 | 0.58 |
| 48 | 99.63 | 99.63 | 98.21 | 63.78 | 0.46 |

Spearman rho over the decision range, bootstrapped over subset seeds:

| Attack | Density | rho | 95% CI | Meets A1 |
|---|---|--:|---|:-:|
| fgsm | dense | 0.830 | [0.830, 0.939] | **no** |
| jsma | sparse | 1.000 | [0.988, 1.000] | yes |
| nes | dense | 1.000 | [0.976, 1.000] | yes |
| pgd | dense | 0.939 | [0.873, 0.939] | yes |

Saturation diagnostic, reported alongside the pre-registered rule and
not as a change to it:

| Attack | ASR at smallest size | at largest | Distinct values | Tied at ceiling | Largest decrease |
|---|--:|--:|--:|--:|--:|
| fgsm | 27.56% | 99.63% | 6 | 3 | -0.0067 pp |
| jsma | 0.77% | 63.78% | 8 | 1 | 3.9948 pp |
| nes | 76.84% | 98.21% | 8 | 1 | 0.0533 pp |
| pgd | 15.44% | 99.63% | 5 | 4 | 0.0000 pp |

**Claim A verdict: PARTIAL** (A1 = False, A2 = True), against the rule fixed in PLAN.md before any number was seen.

**Reading note.** The only dense attack to miss the rho threshold is
FGSM, and the diagnostic above shows why: its curve rises and then
plateaus with several sizes tied at the ceiling, and Spearman is
tie-penalised, so such a curve cannot reach rho = 1 however well it
fits the claim.

Its largest step-to-step decrease is -0.0067pp, between sizes 38 and 48, against a
bootstrap standard error of 0.0060pp on that step. The decrease is therefore about 1.12 standard errors:
marginally larger than one SE, not smaller than it. In absolute
terms it is a few thousandths of a percentage point on an ASR
already above 99%, so it is at the noise floor, but it should not
be described as lying inside the error bar.

The threshold was not moved to accommodate any of this; the verdict
stands and the reason is reported.

### Composition: best-first versus worst-first

| Attack | size 4 | size 8 | size 12 | size 16 |
|---|--:|--:|--:|--:|
| fgsm | 99.4 / 1.8 | 99.9 / 6.1 | 99.9 / 34.7 | 99.9 / 88.1 |
| pgd | 99.8 / 1.2 | 99.9 / 1.4 | 99.9 / 10.7 | 99.9 / 96.9 |
| nes | 98.8 / 54.3 | 98.5 / 87.2 | 98.9 / 91.9 | 98.8 / 98.3 |
| jsma | 17.7 / 0.0 | 17.7 / 0.0 | 17.7 / 0.0 | 17.7 / 0.0 |

Cells are best-first / worst-first conditional ASR %. Sizes at or above
the Tier 1 boundary are omitted because both arms become the same set
there by construction, which the CSV flags as degenerate.

**Reading note.** The sparse half of Finding 3 is confirmed emphatically:
JSMA's best-first value is constant across these sizes and its worst-first
value is zero throughout, so it depends on which features are controllable
and not at all on how many. The dense half does not hold as written: FGSM
and PGD show the largest composition ratios in the table, not the
smallest. What is true is conditional on feature quality, with dense
attacks saturating immediately given good features and scaling with count
only given poor ones.

## C3: hardening on CICIDS2017, MLP target

Source CSVs: `c3_shortlist_weights.csv`, `c3_selection_phase.csv`,
`c3_selection_outcome.csv`, `c3_reduction.csv`, `c3_per_seed.csv`,
`c3_per_class_recall.csv`, `c3_random_pair_control.csv`.

Selection runs entirely inside a 75/25 split of the training partition at
seed 1337, with the scaler refitted on sel_train alone. The refit is done by
fitting a fresh MinMaxScaler to the already-scaled sel_train, which is
mathematically identical to fitting on raw sel_train because the original
scaling is affine per feature. The test fold is never touched during
selection.

| Feature | Mean abs delta | Share of Tier 1 mass |
|---|--:|--:|
| `Bwd Packet Length Min` | 0.0169 | 42.79% |
| `Flow IAT Min` | 0.0167 | 42.28% |
| `Total Length of Fwd Packets` | 0.0038 | 9.62% |
| `Fwd Packet Length Std` | 0.0012 | 3.04% |
| `Flow Bytes/s` | 0.0009 | 2.28% |
| `Fwd IAT Std` | 0.0000 | 0.00% |
| `Flow IAT Std` | 0.0000 | 0.00% |
| `Flow IAT Max` | 0.0000 | 0.00% |

**Reading note.** Two features carry 85.1% of all Tier 1 JSMA
perturbation mass and only 5 of 22 carry any at all. This is the same
concentration the paper found on NSL-KDD, reached independently on a
different dataset with a different feature space. Note also that these are
flow statistics, not host-audit content features, which is the premise of
the content-feature objection; whether the objection is answered depends on
the reduction below, not on the shortlist.

| Phase | Dropped | sel_val ablated % | Reduction |
|---|---|--:|--:|
| single | `Bwd Packet Length Min` | 22.834 | 1.06x |
| single | `Flow IAT Min` | 1.780 | 13.54x |
| single | `Total Length of Fwd Packets` | 28.267 | 0.85x |
| single | `Fwd Packet Length Std` | 13.462 | 1.79x |
| single | `Flow Bytes/s` | 13.106 | 1.84x |
| single | `Fwd IAT Std` | 28.128 | 0.86x |
| pair | `Flow IAT Min+Flow Bytes/s` | 5.921 | 4.07x |
| pair | `Flow IAT Min+Fwd Packet Length Std` | 2.461 | 9.79x |
| pair | `Flow IAT Min+Bwd Packet Length Min` | 2.983 | 8.08x |
| pair | `Flow Bytes/s+Fwd Packet Length Std` | 19.785 | 1.22x |
| pair | `Flow Bytes/s+Bwd Packet Length Min` | 18.247 | 1.32x |
| pair | `Fwd Packet Length Std+Bwd Packet Length Min` | 16.803 | 1.43x |

Best reduction anywhere in the selection pool: **13.54x** (6 of 12 candidates exceed 1.5x).

Best single: `Flow IAT Min` at **13.54x**. Best pair: `Flow IAT Min+Fwd Packet Length Std` at **9.79x**.

**Reading note: pairing makes the intervention weaker here, and
the pair reported below is the weaker one deliberately.** The best
pair reaches 9.79x and the best single reaches
13.54x, a factor of 1.38 in favour of
ablating one feature rather than two. Removing more of the
attack's input surface leaves the attack more successful, which
the monotone intuition behind the procedure does not allow for.

`PLAN.md` fixed the rule as best-pair-on-sel_val before any of
this was measured, so the pair is what the untouched test fold
judges. Switching the unit to a single now would be the post-hoc
re-tuning this round forbids. The finding is therefore about the
procedure rather than about the pair: prescribing a pair costs the
method a 13.54x intervention and reports a
9.79x one. A pre-registered single-feature arm
would have been the better design, and that is a recommendation
for the next round, not a change to this one.

The scope of that criticism is narrow, and overstating it would
be as wrong as ignoring it. On NSL-KDD the prescription worked:
`results/paper_tables.md` records `num_root` alone at 13.45x and
the pair `num_root + num_access_files` at 740.74x, fifty-five
times better than any single feature. A pair being worse than a
single was already visible there too (`num_root + logged_in` at
8.81x), but the procedure still had a pair worth prescribing. The
supported conclusion is that pairing is dataset-dependent and was
validated on one dataset, not that pairing never helps.

### Chosen pair on the untouched test fold, 10 seeds per arm

| Quantity | Value |
|---|--:|
| pair | `Flow IAT Min+Fwd Packet Length Std` |
| baseline conditional ASR | 27.87% |
| ablated conditional ASR | 8.227% |
| reduction | 3.39x |
| bootstrap 95% CI | [2.09x, 6.55x] |
| Welch p | 0.00002 |
| Mann-Whitney p | 0.00077 |
| Cliff's delta | -0.90 |
| evasions behind the ablated rate | 821 (249;77;54;89;150;23;8;25;24;122) |
| change in accuracy | 0.00001 |
| change in F1 | 0.00003 |
| B1 lower bound above 3 | False |
| B3 cost under 0.01 | True |

### Per-class recall on the test fold

Classes with fewer than 100 test flows are flagged; 10 of
27 classes fall below that and their intervals are
too wide to support any claim.

| Class | Flows | Baseline % | Ablated % | Change pp | Wilson width pp | Under 100 flows |
|---|--:|--:|--:|--:|--:|:-:|
| BENIGN | 316514 | 0.05 | 0.05 | 0.00 | 0.0 | no |
| Botnet | 143 | 99.30 | 99.44 | 0.14 | 3.7 | no |
| Botnet - Attempted | 848 | 100.00 | 100.00 | 0.00 | 0.5 | no |
| DDoS | 19004 | 99.99 | 99.98 | -0.00 | 0.0 | no |
| DoS GoldenEye | 1468 | 99.82 | 99.88 | 0.06 | 0.5 | no |
| DoS GoldenEye - Attempted | 17 | 90.00 | 100.00 | 10.00 | 31.0 | yes |
| DoS Hulk | 31557 | 100.00 | 100.00 | 0.00 | 0.0 | no |
| DoS Hulk - Attempted | 120 | 94.58 | 97.50 | 2.92 | 8.2 | no |
| DoS Slowhttptest | 365 | 98.77 | 98.71 | -0.05 | 2.6 | no |
| DoS Slowhttptest - Attempted | 657 | 99.98 | 100.00 | 0.02 | 0.6 | no |
| DoS Slowloris | 800 | 99.67 | 99.76 | 0.09 | 1.0 | no |
| DoS Slowloris - Attempted | 360 | 99.08 | 99.11 | 0.03 | 2.1 | no |
| FTP-Patator | 811 | 99.94 | 99.94 | 0.00 | 0.7 | no |
| FTP-Patator - Attempted | 1 | 80.00 | 90.00 | 10.00 | 79.3 | yes |
| Heartbleed | 2 | 100.00 | 100.00 | 0.00 | 65.8 | yes |
| Infiltration | 8 | 40.00 | 50.00 | 10.00 | 55.7 | yes |
| Infiltration - Attempted | 11 | 40.91 | 16.36 | -24.55 | 49.5 | yes |
| Infiltration - Portscan | 14488 | 99.75 | 99.76 | 0.01 | 0.2 | no |
| Portscan | 31855 | 99.91 | 99.91 | 0.00 | 0.1 | no |
| SSH-Patator | 551 | 98.46 | 98.57 | 0.11 | 2.2 | no |
| SSH-Patator - Attempted | 9 | 15.56 | 21.11 | 5.56 | 41.5 | yes |
| Web Attack - Brute Force | 11 | 100.00 | 100.00 | 0.00 | 25.9 | yes |
| Web Attack - Brute Force - Attempted | 253 | 78.30 | 78.38 | 0.08 | 10.1 | no |
| Web Attack - SQL Injection | 2 | 0.00 | 0.00 | 0.00 | 65.8 | yes |
| Web Attack - SQL Injection - Attempted | 1 | 0.00 | 0.00 | 0.00 | 79.3 | yes |
| Web Attack - XSS | 2 | 100.00 | 100.00 | 0.00 | 65.8 | yes |
| Web Attack - XSS - Attempted | 138 | 82.75 | 83.04 | 0.29 | 12.6 | no |

### Random-pair control

Source CSVs: `c3_random_pair_control.csv` (the run), plus
`c3_control_pairs.csv` and `c3_control_summary.csv` from
`scripts/review3_c3_control_analyse.py`.

Family C-exploratory. Benjamini-Hochberg is applied within the
setting and no replicate or does-not-replicate decision rests on
any number in this subsection. Every verdict elsewhere in this
document is final without it.

20 randomly chosen Tier 1 pairs at 5 training seeds each, against the same 10-seed baseline. Reduction distribution: min 0.94x, median 1.41x, 95th percentile 2.17x, max 4.58x.

The chosen pair achieves 3.39x. Per PLAN.md it counts as
clearly above an arbitrary pair only if it exceeds the 95th percentile
of this distribution: **True**.

Counts out of 20 control pairs: 2 at BH q < 0.05 within the setting, 1 above the chosen pair's point reduction, and 0 clearing the Claim B bound of a bootstrap lower bound above 3. The chosen pair does not clear that bound either (2.09), which is why Claim B does not replicate on this setting whatever the control shows.

Welch here is computed from the persisted group summaries, which
is exact rather than approximate. Mann-Whitney is absent by
choice: it needs the per-seed control values and the control
phase persists only aggregates, and this family is not
decision-bearing, so a second test would buy nothing.

| # | Pair | Ablated % | sd pp | Reduction x | 95% CI | Welch p | BH q | Beats chosen |
|--:|---|--:|--:|--:|---|--:|--:|:-:|
| 17 | Flow IAT Min+Fwd IAT Std | 6.08 | 5.80 | **4.58** | [2.50, 15.18] | 9.17e-05 | 1.83e-03 | yes |
| 15 | Bwd Packet Length Max+Bwd Packet Length Min | 13.65 | 10.31 | **2.04** | [1.24, 4.98] | 3.26e-02 | 1.33e-01 | no |
| 14 | Bwd Packet Length Std+Flow IAT Mean | 14.28 | 7.55 | **1.95** | [1.34, 3.49] | 1.11e-02 | 7.41e-02 | no |
| 2 | Flow Bytes/s+Fwd IAT Mean | 14.87 | 3.72 | **1.87** | [1.46, 2.47] | 8.15e-04 | 8.15e-03 | no |
| 13 | Bwd Packet Length Std+Fwd IAT Mean | 15.15 | 9.71 | **1.84** | [1.15, 3.45] | 3.98e-02 | 1.33e-01 | no |
| 6 | Total Backward Packets+Fwd Packet Length Mean | 15.98 | 9.72 | **1.74** | [1.14, 3.45] | 5.07e-02 | 1.45e-01 | no |
| 10 | Total Fwd Packets+Fwd Packet Length Std | 16.39 | 8.24 | **1.70** | [1.17, 2.90] | 3.34e-02 | 1.33e-01 | no |
| 12 | Flow Duration+Total Backward Packets | 16.80 | 14.01 | **1.66** | [0.95, 4.27] | 1.58e-01 | 2.77e-01 | no |
| 19 | Bwd Packet Length Mean+Flow Bytes/s | 18.58 | 11.87 | **1.50** | [0.92, 2.50] | 1.66e-01 | 2.77e-01 | no |
| 9 | Total Length of Fwd Packets+Flow IAT Max | 19.71 | 8.00 | **1.41** | [1.01, 2.14] | 9.82e-02 | 2.13e-01 | no |
| 3 | Total Fwd Packets+Fwd IAT Std | 19.96 | 7.97 | **1.40** | [1.01, 2.10] | 1.06e-01 | 2.13e-01 | no |
| 4 | Total Length of Fwd Packets+Flow IAT Std | 20.84 | 5.61 | **1.34** | [1.03, 1.76] | 7.26e-02 | 1.81e-01 | no |
| 0 | Total Fwd Packets+Fwd Packet Length Max | 21.61 | 14.79 | **1.29** | [0.81, 2.76] | 4.15e-01 | 5.93e-01 | no |
| 5 | Fwd Packet Length Max+Flow Packets/s | 22.83 | 7.87 | **1.22** | [0.89, 1.65] | 2.76e-01 | 4.25e-01 | no |
| 1 | Fwd IAT Total+Fwd IAT Mean | 23.67 | 11.26 | **1.18** | [0.83, 1.93] | 4.83e-01 | 6.44e-01 | no |
| 16 | Fwd Packet Length Max+Bwd Packet Length Std | 24.78 | 8.93 | **1.12** | [0.83, 1.59] | 5.32e-01 | 6.64e-01 | no |
| 7 | Total Fwd Packets+Fwd Packet Length Mean | 25.19 | 8.26 | **1.11** | [0.83, 1.56] | 5.64e-01 | 6.64e-01 | no |
| 18 | Flow Packets/s+Fwd IAT Mean | 26.09 | 7.62 | **1.07** | [0.81, 1.45] | 6.85e-01 | 7.61e-01 | no |
| 8 | Bwd Packet Length Max+Flow Packets/s | 27.76 | 6.29 | **1.00** | [0.80, 1.30] | 9.78e-01 | 9.78e-01 | no |
| 11 | Fwd Packet Length Max+Bwd Packet Length Mean | 29.68 | 15.91 | **0.94** | [0.67, 1.83] | 8.20e-01 | 8.63e-01 | no |

Exactly one of the 20 random pairs contains `Flow IAT Min`, the stronger half of the chosen pair, and that pair ranks 1 of 20 at 4.58x. It is the only control pair to beat the chosen pair. Read with the selection phase, where `Flow IAT Min` alone scores 13.54x on sel_val against 9.79x for the chosen pair and 1.79x for `Fwd Packet Length Std` alone, the reduction looks like the work of one feature rather than of a pair. The selection numbers are excluded from every family by PLAN.md and cannot carry an inference; the control is held out and not selection, but it is exploratory. So this is a direction for the next round, not a result of this one.

## C4: Random Forest target

Source CSVs: `c4_sweep_{dataset}_merged.csv` (merged from
`c4_sweep_{dataset}_shard*.csv`), `c4_cells_summary.csv`, `c4_rho.csv`,
`c4_monotonicity.csv`, `c4_saturation.csv`, `c4_tier_retention.csv`,
`c4_claimA_verdict.csv`, `c4_shortlist_{dataset}.csv`,
`c4_selection_{dataset}.csv`, `c4_native_pair_{dataset}.csv`,
`c4_reduction_{dataset}.csv`, `c4_per_seed_{dataset}.csv`. The verdict is
produced by `scripts/review3_c4_analyse.py`, which applies the `PLAN.md`
rule mechanically.

JSMA and the gradient attacks do not apply to a forest, which the paper
already states, so NES is the attack throughout.

### nslkdd: nested sweep, NES

| size | mean conditional ASR % | SD pp | Tier 1 retention | cells |
|--:|--:|--:|--:|--:|
| 4 | 0.47 | 0.58 | 1.00 | 15 |
| 8 | 1.53 | 0.52 | 1.00 | 15 |
| 12 | 2.33 | 0.45 | 1.00 | 15 |
| 16 | 2.60 | 0.21 | 1.00 | 15 |
| 24 | 5.10 | 1.73 | 0.67 | 15 |
| 32 | 8.93 | 4.84 | 0.50 | 15 |
| 48 | 22.03 | 8.09 | 0.33 | 15 |

Claim A, dense half, decision range (all sizes). Rule from
`PLAN.md`: rho >= 0.9 with a bootstrap 95% lower bound above 0.5.

| attack | rho | 95% CI | subset seeds | meets A1 |
|---|--:|---|--:|:-:|
| nes | 1.000 | [1.000, 1.000] | 5 | yes |

**Claim A verdict, NSL-KDD random split, Random Forest: partial (dense half only; no sparse attack applies to a forest).** 105 of 105 cells.

A2 is not failed here, it is untestable. There is no sparse attack in this setting: JSMA needs input gradients and does not apply to a forest, ZOO was not affordable at this sample size. A2 is untestable here, not passed.

### nslkdd: hardening, selection phase on sel_val

| phase | dropped | sel_val baseline % | sel_val ablated % | reduction |
|---|---|--:|--:|--:|
| single | `duration` | 3.000 | 2.333 | 1.29x |
| single | `dst_bytes` | 3.000 | 2.500 | 1.20x |
| single | `num_file_creations` | 3.000 | 2.833 | 1.06x |
| single | `src_bytes` | 3.000 | 2.667 | 1.12x |
| pair | `duration+dst_bytes` | 3.000 | 2.000 | 1.50x |
| pair | `duration+src_bytes` | 3.000 | 2.000 | 1.50x |
| pair | `dst_bytes+src_bytes` | 3.000 | 2.167 | 1.38x |

Best reduction anywhere in this pool: **1.50x** (0 of 7 candidates exceed 1.5x).

### nslkdd: hardening

| Comparison | Pair | Same as MLP pair | Ablated % | Reduction | 95% CI | Welch p |
|---|---|:-:|--:|--:|---|--:|
| MLP-selected pair | `num_root+num_access_files` | True | 2.250 | 1.11x | [0.96x, 1.26x] | 0.16083 |
| RF-native pair | `duration+dst_bytes` | False | 1.350 | 1.85x | [1.55x, 2.21x] | 0.00000 |

### cicids: nested sweep, NES

| size | mean conditional ASR % | SD pp | Tier 1 retention | cells |
|--:|--:|--:|--:|--:|
| 4 | 0.00 | 0.00 | 1.00 | 15 |
| 8 | 1.57 | 4.58 | 1.00 | 15 |
| 12 | 30.77 | 19.02 | 1.00 | 15 |
| 16 | 83.37 | 14.03 | 1.00 | 15 |
| 22 | 99.40 | 0.28 | 1.00 | 15 |
| 30 | 99.93 | 0.18 | 0.73 | 15 |
| 38 | 100.00 | 0.00 | 0.58 | 15 |
| 48 | 100.00 | 0.00 | 0.46 | 15 |

Claim A, dense half, decision range (all sizes). Rule from
`PLAN.md`: rho >= 0.9 with a bootstrap 95% lower bound above 0.5.

| attack | rho | 95% CI | subset seeds | meets A1 |
|---|--:|---|--:|:-:|
| nes | 0.994 | [0.976, 0.994] | 5 | yes |

**Reading note.** The nes curve spans 100.0pp and has 2 sizes tied at 100.00%. Spearman is tie-penalised, so rho
cannot reach 1 however well the curve fits Claim A. This is the
same mechanism that cost FGSM the rule in C2; the difference
there was that FGSM had almost no range for the penalty to be
measured against. Source: `c4_saturation.csv`.

**Claim A verdict, CICIDS2017 corrected, Random Forest: partial (dense half only; no sparse attack applies to a forest).** 120 of 120 cells.

A2 is not failed here, it is untestable. There is no sparse attack in this setting: JSMA needs input gradients and does not apply to a forest, ZOO was not affordable at this sample size. A2 is untestable here, not passed.

### cicids: hardening, selection phase on sel_val

| phase | dropped | sel_val baseline % | sel_val ablated % | reduction |
|---|---|--:|--:|--:|
| single | `Fwd Packet Length Max` | 99.833 | 99.500 | 1.00x |
| single | `Total Backward Packets` | 99.833 | 99.500 | 1.00x |
| single | `Total Length of Fwd Packets` | 99.833 | 99.333 | 1.01x |
| single | `Total Length of Bwd Packets` | 99.833 | 99.000 | 1.01x |
| pair | `Total Length of Bwd Packets+Total Length of Fwd Packets` | 99.833 | 99.000 | 1.01x |
| pair | `Total Length of Bwd Packets+Fwd Packet Length Max` | 99.833 | 89.167 | 1.12x |
| pair | `Total Length of Fwd Packets+Fwd Packet Length Max` | 99.833 | 99.833 | 1.00x |

Best reduction anywhere in this pool: **1.12x** (0 of 7 candidates exceed 1.5x).

**Reading note, and it governs how the evaluation below should be
read.** Nothing in the candidate pool meaningfully reduces NES on
sel_val. The pair the procedure selects is therefore the best of a
set of nulls, not a promising intervention, and the test-fold
result below should be read as the procedure finding nothing in
this setting rather than as a specific pair being tried and
failing. The threshold here is the 1.5x fixed for the C3 section
before any ablation was measured, carried over unchanged; this
copy of the guard was added after seeing the pool, which is
disclosed rather than glossed.

### cicids: hardening

| Comparison | Pair | Same as MLP pair | Ablated % | Reduction | 95% CI | Welch p |
|---|---|:-:|--:|--:|---|--:|
| MLP-selected pair | `Flow IAT Min+Fwd Packet Length Std` | True | 99.450 | 1.00x | [1.00x, 1.00x] | 0.34221 |
| RF-native pair | `Total Length of Bwd Packets+Fwd Packet Length Max` | False | 96.800 | 1.03x | [1.01x, 1.05x] | 0.01463 |

## Concentration: a precondition check on Claim B

Source CSV: `c_concentration.csv`, from `scripts/review3_concentration.py`.

`PLAN.md` pre-committed normalised entropy and Gini of per-feature
perturbation mass, the paper's own method from `results/TRANSFERABILITY.md`,
so a nominal dense or sparse label could be checked rather than trusted.
Claim B presumes there are a few features the attack depends on, which is a
statement about concentration: an attack that spreads its mass evenly over
the mutable set cannot be suppressed by any small ablation. The measure is
therefore a precondition on Claim B, fixed before any ablation was run.

| arm | nominal label | normalised entropy | Gini | top-2 mass share | features holding half the mass | precondition met |
|---|---|--:|--:|--:|--:|:-:|
| CICIDS2017 MLP, JSMA (C3) | sparse | 0.3703 | 0.8821 | 85.1% | 2 of 22 | yes |
| CICIDS2017 RF, NES (C4) | dense | 0.9738 | 0.2149 | 18.3% | 8 of 22 | NO |

**Reading note.** The measure confirms the labels in
`results/paper_tables.md` independently of them, and it explains the
forest null rather than excusing it. JSMA concentrates: half its mass
sits in two of twenty-two Tier 1 features, so there is a small set to
remove and the C3 procedure finds one. NES does not: half its mass needs
eight features and no single feature holds a tenth of it, so no pair
could have suppressed it and the C4 pool topping out at 1.12x is the
expected outcome, not a surprise. A null in the forest arms is thus weak
evidence against Claim B, because the precondition Claim B assumes does
not hold for the only attack those arms can use.

## C5: reconciliation with the paper's claims

Source CSV: `c5_reconciliation.csv`.

| Finding | NSL-KDD MLP (paper) | CICIDS2017 MLP | NSL-KDD RF | CICIDS2017 RF |
|---|---|---|---|---|
| Finding 2 | replicate (as published, rho = +1.000 all four attacks) | partial (A1=False, A2=True) | partial (dense half only; no sparse attack applies to a forest); NES rho=1.000 CI[1.000,1.000]; 105/105 cells; A2 untestable (no sparse attack applies to a forest) | partial (dense half only; no sparse attack applies to a forest); NES rho=0.994 CI[0.976,0.994]; 120/120 cells; A2 untestable (no sparse attack applies to a forest) |
| Finding 3 | replicate (as published) | partial: sparse half confirmed (JSMA best/worst 17.7/0.0%, flat in size), dense half contradicted (FGSM ratio 55x at size 4) | not measured | not measured |
| Finding 4 | replicate (as published) | replicate with caveat: random Tier1 retention 0.24 vs nested 0.46 at size 48, so divergence is partly tier dilution | not measured | not measured |
| Finding 5 | replicate (as published; round 2 B1 gives 183.7x [89.6, 828.0] leak-free) | does not replicate: 3.39x [2.09, 6.55], 821 evasions in the ablated arm; suppression half FAILS (lower bound 2.09, rule needs 3); cost half passes (delta accuracy +1.33e-05, delta F1 +2.73e-05) | does not replicate: 1.85x [1.55, 2.21], 27 evasions in the ablated arm; suppression half FAILS (lower bound 1.55, rule needs 3); cost half passes (delta accuracy -2.22e-04, delta F1 -2.39e-04) | does not replicate: 1.03x [1.01, 1.05], 1936 evasions in the ablated arm; suppression half FAILS (lower bound 1.01, rule needs 3); cost half passes (delta accuracy -1.19e-06, delta F1 -2.42e-06) |
| Finding 5, second clause | replicate (as published, within architecture): pair A 8.8x and pair B 740.7x on model 0, both holding on all three seeds (results/HARDENING_MULTIMODEL.md lines 78 to 80) | not tested: the pair was selected and evaluated on one architecture, separated by data fold (sel_val versus the untouched test fold) rather than by model | does not replicate: 1.11x [0.96, 1.26], 45 evasions in the ablated arm; suppression half FAILS (lower bound 0.96, rule needs 3); cost half passes (delta accuracy -5.95e-05, delta F1 -6.44e-05) | does not replicate: 1.00x [1.00, 1.00], 1989 evasions in the ablated arm; suppression half FAILS (lower bound 1.00, rule needs 3); cost half passes (delta accuracy -1.67e-06, delta F1 -3.38e-06) |
| Finding 8 | replicate (as published): JSMA conditional ASR 14.87 / 26.51 / 40.82% across three training seeds at size 16, a 2.75x range (results/MULTI_MODEL_SWEEP.md line 183) | replicate: 17.70% to 43.49% over 10 training seeds (25.79 pp span, 2.46x) on JSMA (sparse), c3_per_seed.csv baseline arm | untestable for sparse attacks (no sparse attack applies to a forest); for NES: 1.50% to 3.00% over 10 training seeds (1.50 pp span, 2.00x) on NES (dense), c4_per_seed_nslkdd.csv baseline arm; across the sweep, 5 of 35 feature subsets move by more than 5 pp between model seeds (max 22.5 pp, median 0.5 pp) | untestable for sparse attacks (no sparse attack applies to a forest); for NES: 99.00% to 100.00% over 10 training seeds (1.00 pp span, 1.01x) on NES (dense), c4_per_seed_cicids.csv baseline arm; across the sweep, 9 of 40 feature subsets move by more than 5 pp between model seeds (max 32.0 pp, median 0.0 pp) |

### What each finding states, and where the statement comes from

**Finding 2.** Under nested feature orderings, vulnerability rises monotonically with the controllable ratio (all four attacks rho = +1.000).

*Definition source:* results/paper_tables.md line 216

**Finding 3.** Dense attacks scale with how many features are controllable; sparse attacks scale with which.

*Definition source:* results/paper_tables.md line 234 (referenced as Finding 3/4)

**Finding 4.** The nested arm diverges increasingly from the random arm with size (bounding comparison, 1.94x / 3.22x / 4.74x at sizes 24 / 32 / 48 on NSL-KDD).

*Definition source:* results/paper_tables.md line 234

**Finding 5.** Targeted feature removal suppresses sparse attacks with negligible change in aggregate detection metrics, and replicates across independently trained models.

*Definition source:* round-3 decision, supplied verbatim (first clause). Corroborated in part at results/paper_tables.md lines 294 to 299; the repo never states the full wording.

**Finding 5, second clause.** A single fixed prescription works: both candidate pairs tested produce substantial reduction on every model, including models from which they were not derived. As published this ranges over training seeds within one architecture; round 3 extends it to a second architecture, which is also the brief's C4 transfer question.

*Definition source:* round-3 decision, supplied verbatim (second clause). The within-architecture evidence is at results/HARDENING_MULTIMODEL.md lines 78 to 80, where pair A and pair B each hold on all three models. No cross-architecture test existed before round 3.

**Finding 8.** Single-target-model adversarial evaluation is not reproducible for sparse attacks. Holding architecture, hyperparameters, data and code constant and varying only the training seed, conditional ASR spans 14.87% to 40.82% on identical feature subsets on the original platform, and 13.15% to 31.12% across five seeds on a rerun on a second platform.

*Definition source:* round-3 decision, supplied verbatim. The 14.87 to 40.82% span is corroborated at results/MULTI_MODEL_SWEEP.md line 183 and results/HARDENING_MULTIMODEL.md lines 24 to 26. The second-platform span 13.15 to 31.12% appears nowhere in the repository and could not be checked here.

No row is blank. Findings 2, 3 and 4 are recoverable from
`results/paper_tables.md`; Findings 5 and 8 were supplied verbatim
as part of the round-3 decisions, because the repository states only
parts of 5 and never names 8. Where a supplied statement cites a
number, the definition source records whether the repository
corroborates it. One does not: the second-platform span in Finding 8,
13.15 to 31.12% across five seeds, appears nowhere in the repository
and is recorded as unchecked rather than as evidence.

