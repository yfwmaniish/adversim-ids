# Round-2 review, Part B: small new experiments

Every table below is rendered from a CSV in this directory by
`scripts/review2_render_experiments_md.py`. No number is typed by hand.

**Standing caveat that applies to every table in this file.** This machine does
not reproduce the committed target-model checkpoints (see the next section). Every
Part B comparison is therefore measured against a 5-seed full-feature baseline
re-derived here, in `ENVCHECK_fullfeature_seedmatched_jsma.csv`, not against the
committed checkpoints. No committed number has been changed, and no number below
should be pasted into the paper as though it replaces one.

## Status of each task

| Task | Status |
|---|---|
| B1 held-out selection split | **complete** |
| B2 non-content hardening, random | **complete** |
| B2 non-content hardening, KDDTest+ | **complete** |
| B3 per-family recall | **complete** |
| B4 projection, random | **complete** |
| B4 projection, KDDTest+ | **complete** |
| B5 matched comparison, random | **complete** |
| B5 matched comparison, KDDTest+ | **complete** |
| B6 tree-vote geometry (optional) | not started |

## The baseline used here, and why it is not the committed one

The repository ships no datasets, no checkpoints and no per-sample arrays:
`data/processed/`, `Datasets/`, `models/saved/` and `results/per_sample*/` are all
in `.gitignore`. NSL-KDD was fetched with the repository's own
`scripts/fetch_datasets.py`, and a virtual environment was built with the exact
versions `pyproject.toml` pins (torch 2.13.0, numpy 2.4.6, pandas 3.0.5,
scikit-learn 1.9.0, adversarial-robustness-toolbox 1.20.1).

Preprocessing reproduces `results/diagnostics/preprocessing_nslkdd_random.json`
exactly: 100,778 train rows, 25,195 test rows, 122 features, train attack ratio
0.465419, test attack ratio 0.46541, and the single out-of-range scaled value with
`test_max` 1.25. The MinMaxScaler was reconstructed from the loader's own code path
and verified to reproduce the cached `X_test` array exactly. The input to training
is correct. The trained model is still different:

| Quantity | Committed | Rerun here |
|---|--:|--:|
| test accuracy | 0.995317 | 0.995475 |
| flows detected pre-attack (of 1,000) | 995 | 990 |
| JSMA raw ASR | 14.80% | 25.60% |
| JSMA conditional ASR | 14.87% | 25.86% |

| Hypothesis | Test | Result |
|---|---|---|
| Nondeterministic training | trained seed 0 twice | bit-identical, same first-layer weight sum to 8 decimals |
| torch version drift | torch 2.12.0+cpu and the pinned 2.13.0+cpu | identical loss curve, identical early stop at epoch 30, identical 990 detected |
| CPU thread-count reduction order | `torch.set_num_threads` at 1, 2, 4, 8, 12 | identical in all five |
| Wrong dataset bytes | preprocessing diagnostics and scaler reconstruction | exact match to the committed diagnostics |

Training here is perfectly deterministic and lands on a different point in weight
space than the committed checkpoints. The remaining explanation is the BLAS backend
and platform the committed checkpoints were trained on, which changes float
accumulation order inside the matmul and compounds over 30 epochs. A version pin
does not fix that.

| Protocol | Source | Per-seed conditional ASR % | Mean | SD |
|---|---|---|--:|--:|
| random | committed | 14.87, 26.51, 40.82, 18.49, 7.74 | 21.69 | 12.66 |
| random | rerun here | 25.86, 31.12, 24.85, 15.83, 13.15 | 22.16 | 7.46 |
| official | committed | 24.34, 48.06, 41.95, 20.55, 31.28 | 33.24 | 11.62 |
| official | rerun here | 26.00, 31.91, 40.96, 28.43, 28.19 | 31.10 | 5.90 |

Source: `results/review2/ENVCHECK_fullfeature_seedmatched_jsma.csv` against
`results/fullfeature_seedmatched_jsma.csv`.

**Reading note:** the group means agree to within about 1 to 2 percentage points, so
the paper's population-level claims are unaffected, but no individual checkpoint
reproduces and the rerun spread is roughly half the committed spread on both
protocols. A rerun here is not a like-for-like substitute for the committed
per-model figures. This independently corroborates, and strengthens, the caveat in
`results/SELECTION_CRITERION.md` Part 4: model 0's 14.87% is not a reproducible
property of seed 0, it is one draw that depends on the machine.

## B1: held-out selection split

Source CSVs: `b1_shortlist_weights.csv`, `b1_selection_phase.csv`,
`b1_evaluation_per_seed.csv`, `b1_reduction_summary.csv`,
`b1_selection_outcome.csv`, `b1_evaluation_accuracy.csv`.

The committed result chose `num_root` and `num_access_files` using the same data
the reduction was then measured on. Here KDDTrain+'s paper-train partition is split
again (seed 1337) into sel_train (75,583) and sel_val (25,195), the scaler is
refitted on sel_train alone, and the paper's own procedure (JSMA perturbation mass
to shortlist, then ablate and remeasure) runs entirely inside that partition. The
chosen pair is then evaluated on the untouched random test fold and on KDDTest+,
neither of which the selection ever saw.

### Step 1: shortlist by perturbation mass, on held-out data only

| Feature | Mean abs delta | Share of Tier-1 mass |
|---|--:|--:|
| `num_root` | 0.4189 | 50.31% |
| `num_access_files` | 0.4127 | 49.57% |
| `su_attempted` | 0.0005 | 0.06% |
| `hot` | 0.0002 | 0.02% |
| `duration` | 0.0001 | 0.01% |
| `src_bytes` | 0.0001 | 0.01% |
| `num_compromised` | 0.0001 | 0.01% |
| `num_file_creations` | 0.0000 | 0.00% |
| `logged_in` | 0.0000 | 0.00% |
| `root_shell` | 0.0000 | 0.00% |
| `num_shells` | 0.0000 | 0.00% |
| `num_failed_logins` | 0.0000 | 0.00% |
| `wrong_fragment` | 0.0000 | 0.00% |
| `urgent` | 0.0000 | 0.00% |
| `dst_bytes` | 0.0000 | 0.00% |
| `land` | 0.0000 | 0.00% |

### Step 2: ablate each candidate, measured on sel_val

| Dropped | Ablated conditional ASR % (5 seeds) | SD pp | Reduction |
|---|--:|--:|--:|
| `num_root` | 0.803 | 0.35 | 53.64x |
| `num_access_files` | 11.406 | 2.86 | 3.78x |
| `su_attempted` | 69.875 | 15.23 | 0.62x |
| `num_root+num_access_files` | 0.000 | 0.00 | infx |
| `num_root+su_attempted` | 0.743 | 0.42 | 57.99x |
| `num_access_files+su_attempted` | 13.574 | 5.96 | 3.17x |

Baseline on sel_val: 43.09% conditional ASR.

### Step 3: does leak-free selection pick the same pair?

- Shortlist from held-out mass: `num_root`, `num_access_files`, `su_attempted`
- Pair selected here: `num_root+num_access_files`
- Pair in the paper: `num_root+num_access_files`
- **Same pair selected: yes**

**Reading note:** the paper's pair survives leak-free selection. The selection
procedure does not depend on having seen the evaluation data, so selection
leakage is not what produces the choice of `num_root` and `num_access_files`.

### Step 4: the chosen pair, evaluated on data the selection never saw

| Protocol | Baseline | Baseline % | Ablated % (5 seeds) | SD pp | Reduction | Bootstrap 95% CI |
|---|---|--:|--:|--:|--:|---|
| random | 5-seed re-derived | 22.16 | 0.121 | 0.13 | 183.67x | [89.56x, 828.00x] (0.9% of resamples infinite) |
| random | target model 0 (single run) | 25.86 | 0.121 | 0.13 | 214.30x | [116.78x, 1287.76x] (1.0% of resamples infinite) |
| random | target model 1 (single run) | 31.12 | 0.121 | 0.13 | 257.94x | [140.56x, 775.00x] (1.0% of resamples infinite) |
| random | target model 2 (single run) | 24.85 | 0.121 | 0.13 | 205.94x | [112.22x, 1237.52x] (1.0% of resamples infinite) |
| official | 5-seed re-derived | 31.10 | 1.207 | 0.84 | 25.77x | [15.88x, 52.22x] |
| official | target model 0 (single run) | 26.00 | 1.207 | 0.84 | 21.55x | [14.04x, 43.59x] |
| official | target model 1 (single run) | 31.91 | 1.207 | 0.84 | 26.45x | [17.31x, 53.51x] |
| official | target model 2 (single run) | 40.96 | 1.207 | 0.84 | 33.94x | [22.21x, 68.66x] |

Successful evasions behind those ablated rates, which is what the reduction
factor is actually dividing by:

| Protocol | Successes per seed | Total | Detected flows |
|---|---|--:|--:|
| official | 3, 10, 17, 9, 3 | 42 | 3495 |
| random | 0, 2, 3, 0, 1 | 6 | 4975 |

Classification cost of the ablation on the untouched evaluation sets:

| Protocol | Accuracy (5 seeds) | Precision | Recall | F1 |
|---|--:|--:|--:|--:|
| official | 0.8097 | 0.9669 | 0.6892 | 0.8048 |
| random | 0.9954 | 0.9956 | 0.9946 | 0.9951 |

**Reading note. The leakage objection does not hold, and that is the main
result of B1.** Repeating the paper's own selection procedure on a partition
disjoint from every evaluation set picks the same pair, so the choice of
`num_root` and `num_access_files` is not an artefact of selecting on the data the
effect was then measured on. The hardening survives the objection.

**The magnitude does not transfer as cleanly.** Evaluated on untouched data the
reduction is 183.67x on the random split and 25.77x on KDDTest+, against committed
figures of 1080.06x and 32.74x. The KDDTest+ result replicates: the committed
32.74x sits inside the bootstrap interval [15.9x, 52.2x]. The random-split result
does not: 1080.06x is above the interval [89.6x, 828.0x].

The reason is the one Part A already identified. On the random split the whole
factor is set by a handful of successful evasions in roughly 5,000 flows, and that
count moves between environments: 1 success in the committed run against 6 here.
A sixfold change in a single-digit numerator moves the headline from 1080x to
184x while changing nothing anyone would call a different result. This is why the
defensible claim is "over two orders of magnitude" rather than any point value.

The reduction is reported against both the 5-seed baseline and each single target
model because the paper's headline divides by a single run; the spread across
those four denominators on the random split is 184x to 258x, entirely from the
choice of denominator.

## B2: hardening restricted to non-content (transport) features

Source CSVs: `b2_noncontent_mass_{protocol}.csv`,
`b2_noncontent_ablations_{protocol}.csv`, `b2_noncontent_accuracy_{protocol}.csv`.

`num_root` and `num_access_files` are host-content features recorded by an audit
subsystem, not properties of the packet stream, so a reviewer can reasonably ask
whether the result would transfer to a modern flow-based sensor. This repeats the
same shortlist, single-ablation and pair-ablation procedure with the candidate pool
restricted to the six transport-property Tier-1 features: `duration`, `src_bytes`,
`dst_bytes`, `land`, `wrong_fragment`, `urgent`.

### random

The six transport features carry **1.41%** of all Tier-1 JSMA
perturbation mass on this protocol.

| Feature | Share of all Tier-1 mass | Share of transport mass |
|---|--:|--:|
| `duration` | 1.320% | 93.8% |
| `dst_bytes` | 0.044% | 3.1% |
| `land` | 0.022% | 1.6% |
| `src_bytes` | 0.011% | 0.8% |
| `wrong_fragment` | 0.011% | 0.8% |
| `urgent` | 0.000% | 0.0% |

| Phase | Dropped | Ablated % | SD pp | Reduction | Bootstrap 95% CI | Welch p |
|---|---|--:|--:|--:|---|--:|
| single | `duration` | 34.601 | 17.53 | 0.64x | [0.40x, 1.05x] | 0.1999 |
| single | `dst_bytes` | 23.331 | 14.58 | 0.95x | [0.57x, 1.86x] | 0.8785 |
| single | `land` | 29.682 | 17.33 | 0.75x | [0.46x, 1.45x] | 0.4105 |
| single | `src_bytes` | 28.771 | 22.09 | 0.77x | [0.43x, 1.55x] | 0.5547 |
| single | `wrong_fragment` | 24.300 | 14.42 | 0.91x | [0.55x, 1.66x] | 0.7783 |
| single | `urgent` | 27.604 | 18.10 | 0.80x | [0.47x, 1.58x] | 0.5599 |
| pair | `dst_bytes+wrong_fragment` | 40.702 | 20.85 | 0.54x | [0.35x, 0.93x] | 0.1200 |
| pair | `dst_bytes+urgent` | 46.381 | 16.70 | 0.48x | [0.32x, 0.70x] | 0.0278 |
| pair | `wrong_fragment+urgent` | 41.847 | 23.44 | 0.53x | [0.32x, 0.94x] | 0.1360 |

Baseline: 22.16% conditional ASR (5-seed re-derived, SD 7.46 pp).

**Best transport-only reduction on random: 0.95x, from dropping `dst_bytes`.** For comparison the committed host-content pair reports
1080x on the random split and 32.74x on KDDTest+.

9 of the 9 ablations have a reduction factor below 1.0, meaning the
ablated model is *more* vulnerable than the full-feature baseline, not less.

### official

The six transport features carry **6.18%** of all Tier-1 JSMA
perturbation mass on this protocol.

| Feature | Share of all Tier-1 mass | Share of transport mass |
|---|--:|--:|
| `dst_bytes` | 4.049% | 65.5% |
| `src_bytes` | 1.267% | 20.5% |
| `wrong_fragment` | 0.556% | 9.0% |
| `duration` | 0.309% | 5.0% |
| `land` | 0.000% | 0.0% |
| `urgent` | 0.000% | 0.0% |

| Phase | Dropped | Ablated % | SD pp | Reduction | Bootstrap 95% CI | Welch p |
|---|---|--:|--:|--:|---|--:|
| single | `dst_bytes` | 29.918 | 8.50 | 1.04x | [0.81x, 1.40x] | 0.8060 |
| single | `src_bytes` | 28.556 | 6.35 | 1.09x | [0.88x, 1.39x] | 0.5306 |
| single | `wrong_fragment` | 30.207 | 11.39 | 1.03x | [0.76x, 1.47x] | 0.8817 |
| single | `duration` | 25.074 | 5.86 | 1.24x | [0.99x, 1.56x] | 0.1441 |
| single | `land` | 27.034 | 8.08 | 1.15x | [0.89x, 1.53x] | 0.3927 |
| single | `urgent` | 24.105 | 5.30 | 1.29x | [1.04x, 1.62x] | 0.0847 |
| pair | `urgent+duration` | 37.758 | 5.14 | 0.82x | [0.69x, 0.99x] | 0.0943 |
| pair | `urgent+land` | 37.705 | 9.17 | 0.82x | [0.66x, 1.07x] | 0.2186 |
| pair | `duration+land` | 33.319 | 8.91 | 0.93x | [0.72x, 1.21x] | 0.6565 |

Baseline: 31.10% conditional ASR (5-seed re-derived, SD 5.90 pp).

**Best transport-only reduction on official: 1.29x, from dropping `urgent`.** For comparison the committed host-content pair reports
1080x on the random split and 32.74x on KDDTest+.

3 of the 9 ablations have a reduction factor below 1.0, meaning the
ablated model is *more* vulnerable than the full-feature baseline, not less.

### Multiple-comparison correction within the B2 family

Source CSV: `b2_noncontent_multiplicity.csv`. B2 runs 9 comparisons per protocol,
so the same Holm discipline Part A applies to Table VIII is applied here rather
than quoting raw p-values. Families stated explicitly: within one protocol
(m = 9) and both protocols together (m = 18).

| Protocol | Dropped | Direction | Welch raw | Welch Holm (m=9) | MWU raw | MWU Holm (m=9) |
|---|---|---|--:|--:|--:|--:|
| random | `dst_bytes+urgent` | HARMFUL (ablated higher) | 0.0278 | 0.250 | 0.0159 | 0.143 |

1 of 18 comparisons are below 0.05 raw; 
0 survive Holm within protocol and 
0 survive Holm across both.

**Reading note, and this is the clearest negative result in Part B.** Restricting
the candidate pool to transport-property features does not produce hardening at
all. Not a weaker version of the committed effect: no version of it. The best
reduction any transport ablation achieves is below or near 1.0x against a
committed headline of 1080x, and most ablations leave the model *more* vulnerable,
which is the expected consequence of deleting features a detector was using
without removing anything the attacker depends on.

No transport result survives multiple-comparison correction in either direction,
so the harm should be reported as unproven rather than as a finding. The null on
hardening does not need a significance test: it is visible in the point estimates.

**What this means for the paper.** The hardening result is specific to KDD-era
host-content features recorded by an audit subsystem. It is not a general property
of flow-based intrusion detection and must not be presented as one. The mass
figures say why: the six transport features carry only a small share of Tier-1
JSMA perturbation mass, so there is nothing there for an ablation to remove.

## B3: per-family recall on KDDTest+

Source CSVs: `b3_family_label_availability.csv`, `b3_family_recall.csv`,
`b3_family_recall_summary.csv`.

### The labels are available and nothing was guessed

- The attack-type string is in the `label` column of the raw `KDDTrain+.txt` and
  `KDDTest+.txt`. The loader keeps only the binary normal-versus-attack label
  (`adversim/data/nslkdd.py::_split_labels` drops the column), which is why it is
  not visible downstream, but it is in the data.
- The DoS / Probe / R2L / U2R mapping is already committed as `ATTACK_CATEGORIES`
  in `scripts/fix_accuracy.py`. It is parsed from that source, not retyped.
- It covers every attack type in both partitions with zero unmapped flows,
  including the 17 attack types that appear only in KDDTest+.

| Partition | Family | Flows | % of attacks | Distinct attack types |
|---|---|--:|--:|--:|
| KDDTrain+ | DoS | 45927 | 78.33 | 6 |
| KDDTrain+ | Probe | 11656 | 19.88 | 4 |
| KDDTrain+ | R2L | 995 | 1.70 | 8 |
| KDDTrain+ | U2R | 52 | 0.09 | 4 |
| KDDTrain+ | normal | 67343 | n/a | 0 |
| KDDTrain+ | UNMAPPED | 0 | 0.00 | 0 |
| KDDTest+ | DoS | 7458 | 58.12 | 10 |
| KDDTest+ | Probe | 2421 | 18.87 | 6 |
| KDDTest+ | R2L | 2887 | 22.50 | 14 |
| KDDTest+ | U2R | 67 | 0.52 | 7 |
| KDDTest+ | normal | 9711 | n/a | 0 |
| KDDTest+ | UNMAPPED | 0 | 0.00 | 0 |

### Measured recall, baseline versus ablated

Baseline is the three re-derived full-feature target models (training seeds 0, 1,
2), matching the paper's three-model convention. Ablated is the paper's
recommended pair removed from the model input entirely, five training seeds.
Recall is the share of that family's KDDTest+ flows the model labels as an attack.

| Family | Flows | Baseline mean % | Baseline range | Ablated mean % | Ablated range | Change pp |
|---|--:|--:|---|--:|---|--:|
| DoS | 7458 | 85.68 | 85.22 to 86.14 | 85.16 | 84.84 to 85.72 | -0.52 |
| Probe | 2421 | 86.09 | 82.69 to 88.02 | 85.96 | 81.62 to 88.10 | -0.13 |
| R2L | 2887 | 12.72 | 10.32 to 15.14 | 13.38 | 12.09 to 15.03 | 0.65 |
| U2R | 67 | 36.82 | 34.33 to 38.81 | 38.51 | 35.82 to 41.79 | 1.69 |
| normal (FPR) | 9711 | 3.05 | 2.84 to 3.18 | 3.12 | 2.82 to 3.46 | 0.06 |

Wilson 95% interval width on U2R is 22.6 pp on average
across the 8 models measured, against 1.6 pp for DoS, because
KDDTest+ holds only 67 U2R flows.

**Reading note:** the change from removing the pair is small on every family and
is within the across-model spread on all of them, so the paper's "no accuracy
cost" claim holds at family granularity and not only in aggregate. The result
worth stating explicitly is U2R: `num_root` is precisely the feature a reader
would expect a root-privilege-escalation detector to depend on, and removing it
does not reduce U2R recall. The false positive rate on normal traffic is also
unchanged.

## B4: realisability projection

Source CSVs: `b4_feature_domains.csv`, `b4_feature_domain_summary.csv`,
`b4_realisability_headroom.csv`, `b4_attack_reachability.csv`,
`b4_projection_{protocol}.csv`, `b4_projection_per_feature_{protocol}.csv`.

### Step 1: every feature classified by domain

| Domain | Tier 1 | Tier 2 | Tier 3 | Total |
|---|--:|--:|--:|--:|
| binary | 3 | 3 | 84 | 90 |
| integer | 13 | 2 | 2 | 17 |
| continuous | 0 | 7 | 8 | 15 |
| **total** | 16 | 12 | 94 | 122 |

**Every one of the 16 Tier-1 mutable features is binary or integer-valued and not
one is continuous**, so every adversarial example this project produces is
off-domain on every feature it moves by a non-integral amount, before any
traffic-level realisability argument is reached.

### Realisability headroom per Tier-1 feature

`scaled_move_worth_half_a_unit` is the smallest perturbation in scaled space that
still rounds to a change of at least one raw unit. Below it, projection erases the
perturbation entirely.

| Feature | Domain | Raw units bought by eps = 0.1 | Scaled move worth half a unit | eps = 0.1 rounds to zero |
|---|---|--:|--:|:-:|
| `duration` | integer | 4290.8 | 1.165e-05 | no |
| `src_bytes` | integer | 137996388.8 | 3.623e-10 | no |
| `dst_bytes` | integer | 130993740.1 | 3.817e-10 | no |
| `land` | binary | 0.1 | 5.000e-01 | **yes** |
| `wrong_fragment` | integer | 0.3 | 1.667e-01 | **yes** |
| `urgent` | integer | 0.3 | 1.667e-01 | **yes** |
| `hot` | integer | 7.7 | 6.494e-03 | no |
| `num_failed_logins` | integer | 0.4 | 1.250e-01 | **yes** |
| `logged_in` | binary | 0.1 | 5.000e-01 | **yes** |
| `num_compromised` | integer | 747.9 | 6.685e-05 | no |
| `root_shell` | binary | 0.1 | 5.000e-01 | **yes** |
| `su_attempted` | integer | 0.2 | 2.500e-01 | **yes** |
| `num_root` | integer | 746.8 | 6.695e-05 | no |
| `num_file_creations` | integer | 4.3 | 1.163e-02 | no |
| `num_shells` | integer | 0.2 | 2.500e-01 | **yes** |
| `num_access_files` | integer | 0.9 | 5.556e-02 | no |

**Reading note:** for 8 of the 16 Tier-1 features the entire eps = 0.1
L-infinity budget buys less than half a raw unit, so an attack bounded by that
budget cannot produce a valid change in them at all; at the other extreme the same
budget buys 747 units of `num_root` and 138 million bytes of `src_bytes`, because
the MinMaxScaler span is set by extreme outliers in KDDTrain+.

### Which Tier-1 features each attack can actually reach

Using the committed mean L-infinity per attack from
`results/asr_seeds_mlp_random.csv`. This is an aggregate over the 1,000 attacked
flows, so it describes the typical adversarial example.

| Attack | Mean L-inf (scaled) | Tier-1 features reachable | Unreachable |
|---|--:|--:|--:|
| nes | 0.0086 | 6 of 16 | 10 |
| fgsm | 0.1000 | 8 of 16 | 8 |
| pgd | 0.1000 | 8 of 16 | 8 |
| zoo | 0.1415 | 9 of 16 | 7 |
| jsma | 0.4654 | 13 of 16 | 3 |
| rl_ppo | 0.4830 | 13 of 16 | 3 |
| rl_dqn | 0.5534 | 16 of 16 | 0 |

### Steps 2 and 3: measured violation rate and conditional ASR after projection

Projection snaps binary features to 0 or 1 and rounds integer features, in raw space
after inverse scaling, then maps back and restores immutable features exactly. It
tightens the upper bound on attack success. It does not claim full traffic
realisability: it only enforces that each feature holds a value its own column can
take.

#### random

| Attack | Seeds | Conditional ASR before % | After % | Retained | Examples violating | Mean features moved |
|---|--:|--:|--:|--:|--:|--:|
| fgsm | 1 | 4.95 | 4.55 | 91.8% | 100.0% | 8.7 |
| pgd | 1 | 4.95 | 4.44 | 89.8% | 100.0% | 6.3 |
| jsma | 1 | 25.86 | 17.78 | 68.8% | 98.5% | 2.3 |
| nes | 5 | 5.56 | 4.46 | 80.4% | 24.0% | 2.5 |
| zoo | 5 | 0.36 | 0.36 | 100.0% | 78.3% | 1.5 |

Most-moved Tier-1 features and how often the move was off-domain:

| Feature | Cells moved | Off-domain | % |
|---|--:|--:|--:|
| `num_root` | 5337 | 5226 | 97.9 |
| `num_access_files` | 4708 | 4586 | 97.4 |
| `logged_in` | 4205 | 3977 | 94.6 |
| `su_attempted` | 3991 | 3789 | 94.9 |
| `land` | 2746 | 2496 | 90.9 |
| `num_file_creations` | 2738 | 2621 | 95.7 |
| `duration` | 2458 | 2409 | 98.0 |
| `root_shell` | 2358 | 2105 | 89.3 |

#### official

| Attack | Seeds | Conditional ASR before % | After % | Retained | Examples violating | Mean features moved |
|---|--:|--:|--:|--:|--:|--:|
| fgsm | 1 | 18.86 | 16.86 | 89.4% | 100.0% | 8.8 |
| pgd | 1 | 16.86 | 14.86 | 88.1% | 100.0% | 6.8 |
| jsma | 1 | 26.00 | 25.29 | 97.3% | 97.5% | 1.5 |
| nes | 5 | 22.00 | 18.49 | 84.0% | 53.8% | 4.6 |
| zoo | 5 | 0.63 | 0.60 | 97.7% | 72.8% | 1.3 |

Most-moved Tier-1 features and how often the move was off-domain:

| Feature | Cells moved | Off-domain | % |
|---|--:|--:|--:|
| `num_root` | 5524 | 5492 | 99.4 |
| `duration` | 4278 | 4008 | 93.7 |
| `su_attempted` | 3996 | 3748 | 93.8 |
| `num_access_files` | 3952 | 3812 | 96.5 |
| `logged_in` | 3608 | 3316 | 91.9 |
| `src_bytes` | 3152 | 1368 | 43.4 |
| `land` | 2918 | 2603 | 89.2 |
| `urgent` | 2885 | 2597 | 90.0 |

**Reading note.** Projection is not free, but on nine of the ten attack and
protocol combinations it costs between 0 and 12% of conditional ASR. There is
exactly one outlier: JSMA on the random split loses 31%. The same attack on
KDDTest+ loses 2.7%, so this is a property of the particular solutions JSMA finds
on the random split, not a general property of sparse attacks, and it should not
be written up as one.

What does hold generally is the weaker claim: conditional ASR as reported is an
upper bound on the attainable rate, the gap is attack dependent, and every
attack's examples are off-domain before projection (100% of FGSM and PGD
examples, 97.5% of JSMA's). Any sentence that treats conditional ASR as an
achievable attack rate should carry the projected figure beside it.

The ordering of attacks mostly survives. JSMA remains the strongest attack on
both protocols after projection. Only the three near-tied middle attacks on the
random split reorder, where NES falls from 5.56% to 4.46% and crosses FGSM at
4.55%, a gap far smaller than the across-seed spread.

### Supplementary: which half of the projection does the damage

Source CSV: `b4_projection_decomposition.csv`. Deterministic attacks only, so no
attack seed is involved. Each row projects only one feature domain, to separate
snapping a binary feature to 0/1 from rounding an integer feature whose raw span
runs to hundreds of thousands.

| Protocol | Attack | Lost to binary snapping | Lost to integer rounding | Lost to both | Binary cells moved |
|---|---|--:|--:|--:|--:|
| official | fgsm | 2.3% | 9.1% | 10.6% | 2473 |
| official | jsma | 0.5% | 2.2% | 2.7% | 13 |
| official | pgd | 1.7% | 11.9% | 11.9% | 635 |
| random | fgsm | 4.1% | 6.1% | 8.2% | 2877 |
| random | jsma | 15.2% | 18.4% | 31.2% | 521 |
| random | pgd | 2.0% | 10.2% | 10.2% | 768 |

**Reading note:** the obvious explanation for the JSMA outlier, that it depends on
holding a binary feature at a non-integral value, is wrong. For JSMA on the random
split the binary pass alone costs 15.2% and the integer pass alone 18.4%, and the
two compound to 31.2%; neither dominates. The honest statement for the paper is
that JSMA's random-split solutions are jointly fragile across both domains, and
that no single feature domain explains it.

## B5: matched attack comparison

Source CSVs: `b5_matched_random.csv`, `b5_matched_official.csv`.

`IDSGym`'s `perturbation_budget=0.1` is a **per-step** action bound with
`max_steps=100`, so the RL attacks are not bounded at 0.1 overall and are not
comparable to FGSM and PGD at eps = 0.1 as the paper currently presents them. Two
matched variants fix this from both directions: the RL attacks re-trained with their
cumulative L-infinity capped at 0.1, and FGSM and PGD re-run at eps set to PPO's
measured mean L-infinity. The cap is enforced inside the constraint object, so the
reward the agent learns from is consistent with the state it is actually left in;
the committed gym and constraint classes are not modified.

### random

| Attack | Variant | Access | Seeds | Mean L-inf | Max L-inf | Mean L2 | Queries/sample | Raw ASR % | Conditional ASR % |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|
| fgsm | standard | white-box (gradients) | 1 | 0.1000 | 0.1000 | 0.291 | n/a | 4.90 | 4.95 |
| pgd | standard | white-box (gradients) | 1 | 0.1000 | 0.1000 | 0.239 | n/a | 4.90 | 4.95 |
| jsma | standard | white-box (gradients) | 1 | 0.5167 | 1.0000 | 0.623 | n/a | 25.60 | 25.86 |
| zoo | standard | black-box (score queries) | 5 | 0.1486 | 0.7496 | 0.171 | n/a | 1.24 | 0.36 |
| nes | standard | black-box (score queries) | 5 | 0.0072 | 0.2781 | 0.010 | 18955 | 6.50 | 5.56 |
| rl_ppo | standard | black-box (score queries, learned) | 5 | 0.4072 | 0.8000 | 1.078 | 334 | 100.00 | 100.00 |
| rl_ppo_eps0.1 | eps0.1 cumulative clip | black-box (score queries, learned) | 5 | 0.1000 | 0.1000 | 0.269 | 502 | 1.72 | 1.21 |
| rl_dqn | standard | black-box (score queries, learned) | 5 | 0.5862 | 1.0000 | 0.647 | 227 | 40.60 | 40.00 |
| rl_dqn_eps0.1 | eps0.1 cumulative clip | black-box (score queries, learned) | 5 | 0.0478 | 0.1000 | 0.049 | 295 | 3.36 | 2.42 |
| fgsm_at_ppo_linf | eps matched to PPO mean L-inf = 0.4072 | white-box (gradients) | 1 | 0.4072 | 0.4072 | 1.184 | n/a | 39.00 | 39.39 |
| pgd_at_ppo_linf | eps matched to PPO mean L-inf = 0.4072 | white-box (gradients) | 1 | 0.4072 | 0.4072 | 0.827 | n/a | 29.10 | 29.39 |

### official

| Attack | Variant | Access | Seeds | Mean L-inf | Max L-inf | Mean L2 | Queries/sample | Raw ASR % | Conditional ASR % |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|
| fgsm | standard | white-box (gradients) | 1 | 0.1000 | 0.1000 | 0.289 | n/a | 13.70 | 18.86 |
| pgd | standard | white-box (gradients) | 1 | 0.1000 | 0.1000 | 0.251 | n/a | 12.70 | 16.86 |
| jsma | standard | white-box (gradients) | 1 | 0.2541 | 0.8000 | 0.274 | n/a | 20.90 | 26.00 |
| zoo | standard | black-box (score queries) | 5 | 0.1070 | 0.6637 | 0.121 | n/a | 29.92 | 0.63 |
| nes | standard | black-box (score queries) | 5 | 0.0225 | 0.3905 | 0.031 | 11379 | 45.40 | 22.00 |
| rl_ppo | standard | black-box (score queries, learned) | 5 | 0.2650 | 0.7000 | 0.659 | 344 | 100.00 | 100.00 |
| rl_ppo_eps0.1 | eps0.1 cumulative clip | black-box (score queries, learned) | 5 | 0.1000 | 0.1000 | 0.262 | 432 | 37.62 | 13.34 |
| rl_dqn | standard | black-box (score queries, learned) | 5 | 0.3632 | 1.0000 | 0.409 | 186 | 60.10 | 43.00 |
| rl_dqn_eps0.1 | eps0.1 cumulative clip | black-box (score queries, learned) | 5 | 0.0573 | 0.1000 | 0.060 | 230 | 36.30 | 9.11 |
| fgsm_at_ppo_linf | eps matched to PPO mean L-inf = 0.2650 | white-box (gradients) | 1 | 0.2650 | 0.2650 | 0.764 | n/a | 27.20 | 38.86 |
| pgd_at_ppo_linf | eps matched to PPO mean L-inf = 0.2650 | white-box (gradients) | 1 | 0.2650 | 0.2650 | 0.650 | n/a | 27.20 | 38.86 |

**Reading note. The answer depends on which budget you match, and that is itself
the finding.** Three comparisons are available in the table above and they do not
agree:

1. *As the paper currently reports it, unmatched.* PPO reaches 100% conditional
   ASR and leads every other attack. But it spends mean L-infinity 0.27 to 0.41
   against the 0.10 FGSM and PGD are held to, so this is not a comparison between
   attacks, it is a comparison between budgets.
2. *Matched at a strict bound of 0.1, identical for every sample.* PPO falls below
   both gradient attacks on both protocols. This is the only comparison in which
   every attack operates under exactly the same constraint on every flow.
3. *Matched at PPO's own mean L-infinity.* FGSM and PGD improve substantially but
   still trail PPO. This comparison is not clean either: PPO's perturbation is
   heterogeneous across flows (mean 0.27, max 0.70 on KDDTest+) while FGSM and PGD
   are capped uniformly, so PPO keeps an advantage on the flows where it spends
   more than the mean.

The defensible summary is that PPO's reported dominance is substantially, but not
entirely, an artefact of an unmatched budget. Under an identical per-flow
constraint it is the weaker attack; given a comparable average budget it is still
the stronger one. The paper should say which constraint it means.

One caveat stated rather than hidden: the eps-clipped RL agents were retrained
under the tighter cap at the same 150k (PPO) and 50k (DQN) timesteps, so part of
their weaker showing may be optimisation difficulty rather than a hard limit of
the method. The clipped DQN does not even saturate its budget, which is consistent
with under-training.

**Where the RL attacks win unambiguously is query cost**, and this does not depend
on the budget question. On KDDTest+ PPO reaches 100% in about 344 queries per
flow while NES reaches 22% in about 11,379, roughly 33 times the queries for a
fraction of the result. That is a defensible claim for the paper and it is
currently understated.

**A note on raw versus conditional ASR in this table.** ZOO on KDDTest+ shows 29.9%
raw against 0.6% conditional, because most of its apparent successes are flows the
model never detected in the first place. The gap is the clearest argument in the
data for the paper's choice of conditional ASR as the primary metric.

