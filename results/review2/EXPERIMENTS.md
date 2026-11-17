# Round-2 review, Part B: small new experiments

## Status of each task

| Task | Status | Why |
|---|---|---|
| B1 held-out selection split | **blocked, not started** | needs target-model retraining; see the blocker below |
| B2 non-content-feature hardening | **blocked, not started** | needs target-model retraining |
| B3 per-family recall | **prerequisite answered, measurement blocked** | the labels and the mapping are both in the repo, so this is not a data problem; the measurement needs retraining |
| B4 realisability projection | **step 1 delivered, steps 2 and 3 blocked** | the feature-domain classification needs only the dataset; projecting adversarial examples needs the models |
| B5 matched-comparison table | **not started** | gated on your go-ahead for the PPO cost, and on the same blocker |
| B6 tree-vote geometry | **not started** | optional, and gated on B1 to B5 |

## The blocker: this machine does not reproduce the committed target models

Nothing in Part B can be compared to a committed number until this is resolved, so
per the ground rule I stopped rather than producing numbers against a different
model population.

### What was set up

The repository ships no datasets, no checkpoints and no per-sample arrays:
`data/processed/`, `Datasets/`, `models/saved/` and `results/per_sample*/` are all
in `.gitignore`. NSL-KDD was fetched with the repository's own
`scripts/fetch_datasets.py`, and a virtual environment was built with the exact
versions `pyproject.toml` pins (torch 2.13.0, numpy 2.4.6, pandas 3.0.5,
scikit-learn 1.9.0, adversarial-robustness-toolbox 1.20.1).

### The data is bit-identical, the model is not

Preprocessing reproduces `results/diagnostics/preprocessing_nslkdd_random.json`
exactly: 100,778 train rows, 25,195 test rows, 122 features, train attack ratio
0.465419, test attack ratio 0.46541, and the single out-of-range scaled value with
`test_max` 1.25. The MinMaxScaler was also reconstructed from the loader's own code
path and verified to reproduce the cached `X_test` array exactly. So the input to
training is correct.

Retraining the model-0 full-feature MLP (NSL-KDD random, seed 0) with the
repository's own procedure gives a different model:

| Quantity | Committed | Rerun here |
|---|--:|--:|
| test accuracy | 0.995317 | 0.995475 |
| flows detected pre-attack (of 1,000) | 995 | 990 |
| JSMA raw ASR | 14.80% | 25.60% |
| JSMA conditional ASR | 14.87% | 25.86% |

### What was ruled out

| Hypothesis | Test | Result |
|---|---|---|
| Nondeterministic training | trained seed 0 twice | bit-identical, same first-layer weight sum to 8 decimals |
| torch version drift | torch 2.12.0+cpu and the pinned 2.13.0+cpu | identical loss curve, identical early stop at epoch 30, identical 990 detected |
| CPU thread-count reduction order | `torch.set_num_threads` at 1, 2, 4, 8, 12 | identical in all five |
| Wrong dataset bytes | preprocessing diagnostics and scaler reconstruction | exact match to the committed diagnostics |

Training here is perfectly deterministic and lands on a different point in weight
space than the committed checkpoints. The remaining explanation is the BLAS backend
and platform the committed checkpoints were trained on, which changes float
accumulation order inside the matmul and compounds over 30 epochs. That is not
something a version pin fixes.

### How far off is it

The per-seed values do not match, but the population does:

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
protocols, which means a rerun here is not a like-for-like substitute for the
committed per-model figures.

**This independently corroborates a caveat the paper already makes.**
`results/SELECTION_CRITERION.md` Part 4 says a given model's reduction factor should
be read as accurate to roughly a factor of two. The present finding is stronger:
model 0's 14.87% is not a reproducible property of seed 0 at all, it is one draw
that depends on the machine. Quoting 14.87 / 26.51 / 40.82 as though they identify
three specific models overstates what a reader can reproduce.

## B3 prerequisite: the attack-family labels are available

Source CSV: `results/review2/b3_family_label_availability.csv`.

You asked me to say what is missing rather than guess a mapping. Nothing is missing,
and no mapping had to be guessed:

- The attack-type string is present in the raw files, in the `label` column of
  `KDDTrain+.txt` and `KDDTest+.txt`. The loader keeps only the binary
  normal-versus-attack label (`adversim/data/nslkdd.py::_split_labels` drops the
  column), which is why it is not visible downstream, but it is in the data.
- The DoS / Probe / R2L / U2R mapping is already committed, as `ATTACK_CATEGORIES`
  in `scripts/fix_accuracy.py`. It is imported from there, not retyped.
- That committed mapping covers every attack type in both partitions with zero
  unmapped flows, including the 17 attack types that appear only in KDDTest+.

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

**Reading note:** U2R is the reason this measurement is worth doing and also the
reason it will be imprecise, because KDDTest+ holds only 67 U2R flows against 7458 DoS flows, so a per-family recall interval for U2R will be very wide whatever the result.

The measurement itself, recall per family for the baseline and ablated models across
three models by five seeds, still needs the retraining decision.

## B4 step 1: every NSL-KDD feature classified by domain

Source CSVs: `results/review2/b4_feature_domains.csv` (all 122 features),
`b4_feature_domain_summary.csv`, `b4_realisability_headroom.csv`,
`b4_attack_reachability.csv`. Classification is from the training partition only.

| Domain | Tier 1 | Tier 2 | Tier 3 | Total |
|---|--:|--:|--:|--:|
| binary | 3 | 3 | 84 | 90 |
| integer | 13 | 2 | 2 | 17 |
| continuous | 0 | 7 | 8 | 15 |
| **total** | 16 | 12 | 94 | 122 |

**Reading note, and the headline of this section:** every one of the 16 Tier-1
mutable features is binary or integer-valued and not one of them is continuous, so
*every* adversarial example this project produces is off-domain on every feature it
moves by a non-integral amount, before any traffic-level realisability argument is
even reached.

### Realisability headroom per Tier-1 feature

`scaled_move_worth_half_a_unit` is the smallest perturbation in scaled space that
still rounds to a change of at least one raw unit. Below it, projection erases the
perturbation entirely.

| Feature | Domain | Raw units bought by eps = 0.1 | Scaled move worth half a unit | eps = 0.1 rounds to zero |
|---|---|--:|--:|:-:|
| duration | integer | 4290.8 | 1.165e-05 | no |
| src_bytes | integer | 137996388.8 | 3.623e-10 | no |
| dst_bytes | integer | 130993740.1 | 3.817e-10 | no |
| land | binary | 0.1 | 5.000e-01 | **yes** |
| wrong_fragment | integer | 0.3 | 1.667e-01 | **yes** |
| urgent | integer | 0.3 | 1.667e-01 | **yes** |
| hot | integer | 7.7 | 6.494e-03 | no |
| num_failed_logins | integer | 0.4 | 1.250e-01 | **yes** |
| logged_in | binary | 0.1 | 5.000e-01 | **yes** |
| num_compromised | integer | 747.9 | 6.685e-05 | no |
| root_shell | binary | 0.1 | 5.000e-01 | **yes** |
| su_attempted | integer | 0.2 | 2.500e-01 | **yes** |
| num_root | integer | 746.8 | 6.695e-05 | no |
| num_file_creations | integer | 4.3 | 1.163e-02 | no |
| num_shells | integer | 0.2 | 2.500e-01 | **yes** |
| num_access_files | integer | 0.9 | 5.556e-02 | no |

**Reading note:** for 8 of the 16 Tier-1 features the entire eps = 0.1
L-infinity budget buys less than half a raw unit, so an attack bounded by that
budget cannot produce a valid change in them at all; at the other extreme the same
budget buys 747 units of `num_root` and 138 million bytes of `src_bytes`, because
the MinMaxScaler span is set by extreme outliers in KDDTrain+.

### Which Tier-1 features each attack can actually reach

Using the committed mean L-infinity per attack from
`results/asr_seeds_mlp_random.csv`. This is an aggregate over the 1,000 attacked
flows, so it describes the typical adversarial example rather than giving a
per-sample count; the per-sample version is part of the blocked work.

| Attack | Mean L-inf (scaled) | Tier-1 features reachable | Unreachable |
|---|--:|--:|--:|
| nes | 0.0086 | 6 of 16 | 10 |
| fgsm | 0.1000 | 8 of 16 | 8 |
| pgd | 0.1000 | 8 of 16 | 8 |
| zoo | 0.1415 | 9 of 16 | 7 |
| jsma | 0.4654 | 13 of 16 | 3 |
| rl_ppo | 0.4830 | 13 of 16 | 3 |
| rl_dqn | 0.5534 | 16 of 16 | 0 |

**Reading note:** NES, the attack with the smallest measured perturbation, can
produce a valid change in only 6 of the 16 features it is nominally allowed to
touch, and FGSM and PGD in only 8, which means a meaningful part of the reported
constrained ASR for the low-magnitude attacks is already unrealisable at the feature
domain level; DQN at L-inf 0.55 is the only attack that can reach all 16.

Steps 2 and 3 of B4, the measured share of adversarial examples that violate the
domains and the conditional ASR before and after projection, need the adversarial
arrays and therefore the models.

## B1, B2, B5, B6

Not started, pending your decision on the blocker. B5 additionally needs your
go-ahead on the PPO cost, which I have not estimated in detail because the estimate
would be meaningless until the target-model question is settled.

