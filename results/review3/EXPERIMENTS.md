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

> **C3 evaluation is still running.** Selection is complete and chose `Flow IAT Min+Fwd Packet Length Std` (sel_val 9.79x). The test-fold evaluation of that pair over 10 baseline and 10 ablated seeds has not finished, so no test-fold number is reported here yet and Claim B is undecided for this setting.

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
| 4 | 0.67 | 0.68 | 1.00 | 6 |
| 8 | 1.50 | 0.45 | 1.00 | 6 |
| 12 | 2.17 | 0.41 | 1.00 | 6 |
| 16 | 2.50 | 0.00 | 1.00 | 6 |
| 24 | 6.60 | 2.33 | 0.67 | 5 |
| 32 | 13.10 | 5.65 | 0.50 | 5 |
| 48 | 27.20 | 9.24 | 0.33 | 5 |

Claim A, dense half, decision range (all sizes). Rule from
`PLAN.md`: rho >= 0.9 with a bootstrap 95% lower bound above 0.5.

| attack | rho | 95% CI | subset seeds | meets A1 |
|---|--:|---|--:|:-:|
| nes | 1.000 | [0.991, 1.000] | 5 | yes |

**Claim A verdict, NSL-KDD random split, Random Forest: pending (sweep incomplete).** 39 of 105 cells.

A2 is not failed here, it is untestable. There is no sparse attack in this setting: JSMA needs input gradients and does not apply to a forest, ZOO was not affordable at this sample size. A2 is untestable here, not passed.

### nslkdd: hardening, selection phase on sel_val

| phase | dropped | sel_val baseline % | sel_val ablated % | reduction |
|---|---|--:|--:|--:|
| single | `duration` | 3.000 | 2.333 | 1.29x |
| single | `dst_bytes` | 3.000 | 2.500 | 1.20x |

Best reduction anywhere in this pool: **1.29x** (0 of 2 candidates exceed 1.5x).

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

| Finding | Definition source | NSL-KDD MLP (paper) | CICIDS2017 MLP | NSL-KDD RF | CICIDS2017 RF |
|---|---|---|---|---|---|
| Finding 2 | results/paper_tables.md line 216 | replicate (as published, rho = +1.000 all four attacks) | partial (A1=False, A2=True) | pending (sweep incomplete); NES rho=1.000 CI[0.991,1.000]; 39/105 cells; A2 untestable (no sparse attack applies to a forest) | partial (dense half only; no sparse attack applies to a forest); NES rho=0.994 CI[0.976,0.994]; 120/120 cells; A2 untestable (no sparse attack applies to a forest) |
| Finding 3 | results/paper_tables.md line 234 (referenced as Finding 3/4) | replicate (as published) | partial: sparse half confirmed (JSMA best/worst 17.7/0.0%, flat in size), dense half contradicted (FGSM ratio 55x at size 4) | not measured | not measured |
| Finding 4 | results/paper_tables.md line 234 | replicate (as published) | replicate with caveat: random Tier1 retention 0.24 vs nested 0.46 at size 48, so divergence is partly tier dilution | not measured | not measured |
| Finding 5 | results/paper_tables.md lines 294-299, partial | replicate (as published; round 2 B1 gives 183.7x [89.6, 828.0] leak-free) | not measured | not measured | not measured |
| Finding 8 | NOT IN REPO | nan | nan | nan | nan |
| Transfer of the MLP-selected pair to the forest | round-3 brief, part C4 | n/a (this is the source setting) | nan | not measured | not measured |

**1 finding(s) could not be defined from the repository**
and are left blank rather than guessed: Finding 8. The repository has no enumerated
findings list; Findings 2, 3 and 4 are recoverable from
`results/paper_tables.md`, Finding 5 only partially, and Finding 8 does
not appear anywhere. Their exact statements are needed from the author
before those rows can be filled.

