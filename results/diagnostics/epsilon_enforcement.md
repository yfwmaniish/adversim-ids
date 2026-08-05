# Epsilon enforcement diagnostic (Issue 1)

Investigation only -- no attack implementation, constraint mask, or
model was modified to produce this. FGSM, eps=0.1, N=100 samples per
dataset, current codebase (MinMaxScaler CICIDS2017 loader).

**L2/Linf reporting space:** `perturbation_distance()` (`adversim/evaluation/metrics.py`) is called with whatever arrays the caller passes -- in every script in this repo (`run_attack_suite.py`, `rerun_seeds.py`, `rerun_cicids.py`, `full_benchmark.py`), that is `ds.X_test` directly, which is the *scaled* [0,1] MinMaxScaler output, never the raw feature matrix. There is no raw-space code path for L2 reporting anywhere in this codebase -- L2 has always been computed in scaled space, for both datasets, in the current code.

---

### NSL-KDD (random split), FGSM -> MLP

- scaler: `MinMaxScaler`
- observed scaled range: [0.000000, 1.250000]
- features: 122 total, 16 mutable
- eps: 0.1
- N samples: 100
- max elementwise |delta|: **0.100000**
- eps bound (eps + 1e-6): 0.100001
- bound check (max|delta| <= eps): **PASS**
- mean L2(delta): 0.282949
- mean Linf(delta): 0.100000
- L2 bound if eps enforced per-mutable-feature (eps*sqrt(n_mutable)): 0.400000
- features with non-zero delta: 16 of 16 mutable
- non-zero-delta feature names: ['duration', 'src_bytes', 'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations', 'num_shells', 'num_access_files']
- non-zero delta on an IMMUTABLE feature: none
- mutable-set containment check: **PASS**

---

### CICIDS2017 (original), FGSM -> MLP

- scaler: `MinMaxScaler`
- observed scaled range: [-2.332242, 1.349487]
- features: 78 total, 22 mutable
- eps: 0.1
- N samples: 100
- max elementwise |delta|: **0.100000**
- eps bound (eps + 1e-6): 0.100001
- bound check (max|delta| <= eps): **PASS**
- mean L2(delta): 0.353332
- mean Linf(delta): 0.089000
- L2 bound if eps enforced per-mutable-feature (eps*sqrt(n_mutable)): 0.469042
- features with non-zero delta: 22 of 22 mutable
- non-zero-delta feature names: ['feature_1', 'feature_2', 'feature_3', 'feature_4', 'feature_5', 'feature_6', 'feature_7', 'feature_8', 'feature_9', 'feature_10', 'feature_11', 'feature_12', 'feature_13', 'feature_14', 'feature_15', 'feature_16', 'feature_17', 'feature_18', 'feature_19', 'feature_20', 'feature_21', 'feature_22']
- non-zero delta on an IMMUTABLE feature: none
- mutable-set containment check: **PASS**

---

## Verdict: CLEAN

Both the epsilon bound and the mutable-feature containment hold on the current codebase for both datasets. The FGSM attack path is enforcing eps correctly on CICIDS2017 exactly as it does on NSL-KDD.

## Note: `feature_1, feature_2, ...` names for CICIDS2017 above are a pre-existing loader quirk, not new

`CICIDS2017Dataset.load_and_preprocess()`'s cache-hit branch (unchanged in this
task) reassigns generic placeholder names instead of re-reading real column
names from the CSVs. It does not affect this diagnostic's correctness --
containment is checked against the boolean mask by index, not by name -- but
it means the printed names above are not the real feature identities. The
real names for the first 5 mutable indices are `Flow Duration`,
`Total Fwd Packets`, `Total Backward Packets`, `Total Length of Fwd Packets`,
`Total Length of Bwd Packets` (from `adversim/data/cicids2017.py`'s
`MUTABLE_RAW_FEATURES`, in order).

## Ancillary check: pre-attack out-of-range mutable values (not part of the
epsilon question, but adjacent to it)

Measured directly on the full test sets (not just the N=100 diagnostic
sample), fraction of rows with at least one *mutable* feature already outside
[0,1] **before any attack runs**:

| dataset | rows affected | min | max |
|---|--:|--:|--:|
| NSL-KDD random | 1 / 25,195 (0.004%) | 0.0000 | 1.2500 |
| CICIDS2017 original | 3 / 565,877 (0.001%) | 0.0000 | 1.3495 |

Negligible in both cases -- this is the same train-fit/test-transform overflow
already documented for NSL-KDD's *official* split elsewhere (there, 0.027%
of rows, max 2.5), just smaller here since these are same-file random splits
rather than a genuinely held-out partition. It does not explain any
part of the historical 5.953 CICIDS2017 L2 figure -- three rows out of 566
thousand cannot move a mean by four orders of magnitude.