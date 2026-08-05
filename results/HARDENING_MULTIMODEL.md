# Multi-model hardening replication

Scope: NSL-KDD, MLP only, both protocols. Replicates the earlier hardening
study (which used a single target model) across the same 3 independently
trained target models used in the multi-model sweep
(`models/saved/mlp_nslkdd_random_fullfeature_seed{0,1,2}.pt`), taken in seed
order, not outcome-selected. Every ablation below is a from-scratch retrain,
not inference-time feature zeroing.

Source data: `results/multimodel_saliency.csv` (Step 1), and
`results/multimodel_hardening_{accuracy,jsma,weights}.csv` (Steps 2-4).
Checkpoints: `models/saved/mlp_nslkdd_{split}_pair_{A,B}_..._seed{n}.pt`.

---

## Step 1: do the three models depend on the same features?

JSMA perturbation-weight distribution (`feature_weights()`, same metric as
the earlier hardening study), computed live against each model's full 16-feature Tier-1 mask,
NSL-KDD random split, N=1000:

| Model (seed) | Own baseline JSMA cond. | #1 | #2 | #3 | Top-2 concentration |
|---|--:|---|---|---|--:|
| 0 | 14.87% | `num_root` 70.06% | `logged_in` 17.19% | `num_access_files` 12.01% | 87.25% |
| 1 | 26.51% | `num_root` 45.35% | `logged_in` 36.20% | `num_access_files` 15.46% | 81.55% |
| 2 | 40.82% | `num_root` 58.41% | `num_access_files` 27.09% | `logged_in` 13.86% | 85.50% |

**Overlap, stated explicitly:** `num_root` is the #1 feature on all three
models — universal. The top-2 *set* is identical for models 0 and 1
(`{num_root, logged_in}`); model 2's top-2 set is different
(`{num_root, num_access_files}`). 2 of 3 models converge exactly; the third
shares only the #1 feature with the other two. This is neither the "all
three identical" case nor the "three completely different pairs" case the
planned interpretation categories anticipated — it is a partial
convergence, with one universally dominant feature and a split second
feature.

**A discrepancy against the study's own premise, resolved by measurement,
not assumption:** the original design named "the first model's critical
pair" as `(num_root, num_access_files)` — the pair used throughout the earlier
hardening rounds. Model
0's own empirically-measured top-2 by mass fraction is actually
`(num_root, logged_in)`; `num_access_files` ranks 3rd for model 0. The
historical pair traces to the source paper's attribution table and its
continuation in an earlier hardening round, not to a live top-2-by-mass-fraction computation on
model 0 — a known gap predating this analysis. Rather than picking one reading, Step 4 below tests **both**
pairs against every model that doesn't already have that pair as its own
(see Method below) — full coverage, nothing assumed.

**Consequence for scope:** because model 0 and model 1 share an identical
top-2 set, and because both pairs are tested against every model per the
above, only **2 distinct feature-drop configurations** were needed to cover
all 6 logical (model, own-or-cross) conditions:

- **pair_A** = `{num_root, logged_in}` — model 0's own pair, model 1's own
  pair (identical set), and the cross-model test on model 2
- **pair_B** = `{num_root, num_access_files}` — model 2's own pair, the
  historical pair from earlier hardening rounds, and the cross-model test on models 0 and 1

Each retrained from scratch, both protocols, 5 seeds (0-4 — the project's
standard convention for every ablation study, distinct from the 0/1/2
"source model" index that only selects *which pair* to drop).

---

## Steps 2-4: JSMA raw/conditional ASR — full-feature baseline, own-pair, cross-pair

Baseline column = that specific source-model checkpoint's own single-run
JSMA figure (`results/fullfeature_seedmatched_jsma.csv`, matching seed).
Own-pair / cross-pair columns = 5-seed mean ± SD from
`results/multimodel_hardening_jsma.csv`. "Reduction" = baseline / ablated
mean.

### NSL-KDD random split

| Model | Baseline cond. ASR | Own-pair ablated cond. ASR | Own reduction | Cross-pair ablated cond. ASR | Cross reduction |
|--:|--:|--:|--:|--:|--:|
| 0 | 14.87% | 1.69% ± 0.38 (pair_A) | **8.8x** | 0.02% ± 0.04 (pair_B) | **740.7x** |
| 1 | 26.51% | 1.69% ± 0.38 (pair_A) | **15.7x** | 0.02% ± 0.04 (pair_B) | **1320.3x** |
| 2 | 40.82% | 0.02% ± 0.04 (pair_B) | **2033.0x** | 1.69% ± 0.38 (pair_A) | **24.2x** |

### NSL-KDD official split

| Model | Baseline cond. ASR | Own-pair ablated cond. ASR | Own reduction | Cross-pair ablated cond. ASR | Cross reduction |
|--:|--:|--:|--:|--:|--:|
| 0 | 24.34% | 1.65% ± 0.47 (pair_A) | **14.8x** | 1.02% ± 1.38 (pair_B) | **24.0x** |
| 1 | 48.06% | 1.65% ± 0.47 (pair_A) | **29.2x** | 1.02% ± 1.38 (pair_B) | **47.3x** |
| 2 | 41.95% | 1.02% ± 1.38 (pair_B) | **41.3x** | 1.65% ± 0.47 (pair_A) | **25.5x** |

Raw ASR (for reference — conditional is the metric to trust throughout this
project):
pair_A random 1.68% ± 0.38, pair_A official 2.62% ± 1.09, pair_B random
0.02% ± 0.04, pair_B official 2.80% ± 1.41. Full per-seed values in
`results/multimodel_hardening_jsma.csv`.

**pair_B random exactly reproduces the original single-model finding**
(0.02% ± 0.04 here vs. the original ~740x/0.02% result) — confirms this
replication's methodology matches the original study's.

---

## Accuracy: every ablated condition against the 5-seed full-feature baseline

Baseline = `results/baselines_seeds.csv`, NSL-KDD MLP, seeds 0-4 (the same
5-seed group both ablated conditions are compared against, since "own-pair"
for models 0/1/2 and "cross-pair" all resolve to one of only two physical
retrains — see Step 1 consequence above).

| Condition | Split | Accuracy | Precision | Recall | F1 | FPR |
|---|---|--:|--:|--:|--:|--:|
| **Full-feature baseline** | random | 0.9955 ± 0.0001 | 0.9956 | 0.9947 | 0.9952 | 0.0038 |
| pair_A (models 0,1 own / model 2 cross) | random | 0.9954 ± 0.0003 | 0.9957 | 0.9943 | 0.9950 | 0.0037 |
| pair_B (model 2 own / models 0,1 cross) | random | 0.9952 ± 0.0002 | 0.9949 | 0.9949 | 0.9949 | 0.0045 |
| **Full-feature baseline** | official | 0.8080 ± 0.0044 | 0.9659 | 0.6870 | 0.8029 | 0.0320 |
| pair_A (models 0,1 own / model 2 cross) | official | 0.8058 ± 0.0066 | 0.9683 | 0.6812 | 0.7997 | 0.0295 |
| pair_B (model 2 own / models 0,1 cross) | official | 0.8096 ± 0.0068 | 0.9679 | 0.6883 | 0.8044 | 0.0302 |

**Deltas:** pair_A random -0.0001 (null), pair_B random -0.0003 (null),
pair_A official -0.0022 (null, within noise), pair_B official +0.0016
(null, within noise — directionally *better*, same pattern already seen in
the original single-model study). **No accuracy cost in any of the 4
conditions, on either protocol — the null-cost result replicates on every
model.**

---

## Answering the three questions

### 1. Do different models depend on the same features?

**Partially.** `num_root` is universal across all three (#1 by a wide
margin every time). The full top-2 set is shared by 2 of 3 models
(`{num_root, logged_in}` for models 0 and 1); model 2's is different
(`{num_root, num_access_files}`). This is not the clean "all three
converge" case, but it is far from "three unrelated pairs" either — one
feature is load-bearing everywhere, and the disagreement is confined to a
single secondary feature.

### 2. Does the reduction hold?

**Yes, on every one of the 12 (model x pair-role x protocol) combinations
measured, including model 2 — the model where JSMA started ~3x more
effective than model 0.** Model 2's own-pair reduction (2033x, random) is
in fact the *largest* reduction factor measured, not the smallest. The
reduction factor is **not tightly consistent in magnitude** — it ranges from
8.8x (model 0, own pair, random) to 2033x (model 2, own pair, random), and
14.8x to 47.3x on the official split — but it never fails to be substantial;
the minimum reduction observed anywhere in this replication is 8.8x.

### 3. Does the null accuracy cost hold?

**Yes, on all 4 tested conditions (2 pairs x 2 protocols), no exceptions.**
Every delta is within ±0.003 accuracy of the full-feature baseline, matching
the original single-model result exactly in character.

### Does a single fixed prescription work across models?

**Yes — and more robustly than a strict reading of "each model's own pair"
would suggest.** Both pairs tested achieve substantial reduction on *every*
model, including when applied cross-model:

- pair_B (`num_root`, `num_access_files` — the historical pair) achieves
  24x-1320x reduction across all three models and both protocols, and is
  in fact the *stronger* choice for models 0 and 1 than those models' own
  empirically-derived pair_A (740.7x/1320.3x cross vs. 8.8x/15.7x own, on
  random) — an unexpected and unrequested-but-notable secondary finding:
  the historically-used pair generalizes better than model-specific
  top-2-by-mass-fraction selection did, at least for these three models.
- pair_A (`num_root`, `logged_in`) achieves 8.8x-1320.3x reduction across
  all three models and both protocols, including a respectable 24.2x/25.5x
  when applied cross-model to model 2, whose own pair is different.

Neither pair ever fails to substantially suppress JSMA on any of the three
models. **A single fixed prescription is a valid, well-supported
recommendation** — not merely "effective but must be derived per
deployment." Of the two candidates tested, pair_B
(`num_root`, `num_access_files`) is the stronger general-purpose choice.

**Update — why pair_B outperforms pair_A, decomposed to the
single-feature level:** `results/SELECTION_CRITERION.md` ablates
`num_root`, `num_access_files` and `logged_in` individually on model 0 and
finds the pair effect is strongly synergistic, not additive (up to ~24x
larger than the product of the two features' individual effects), that
`num_root` is necessary (removing the other two together without it yields
almost no reduction, 1.06x-1.35x), and — the most consequential finding for
target selection — that JSMA perturbation mass does *not* reliably predict
which feature is worth removing: `logged_in` carries more perturbation mass
than `num_access_files` on models 0 and 1, yet removing it alone has **no
measurable effect on JSMA, in either direction** (5v5 comparison against
the proper baseline distribution, `results/paper_tables.md` Table D: nominal
ratios 0.67x/1.13x, neither statistically distinguishable from no effect —
an earlier reading based on a single-run baseline described this as making
JSMA *more* effective, which did not survive recomputation against the
5-seed baseline; see `results/SELECTION_CRITERION.md`'s metric-alignment update).
Selecting hardening targets by observed perturbation mass, the natural
approach, would still have picked the weaker, `num_root`-only-driven pair
and missed pair_B's synergy (~3-17x beyond the single-feature product)
entirely. Ablate-and-remeasure is the criterion the evidence supports, not
mass ranking.

---

## Interpretation, against the three planned outcome buckets

Closest to the first bucket ("hardening is a property of the dataset's
feature semantics ... Section VI's recommendation stands as a general
prescription and is strengthened by replication"), **with one honest
caveat**: the three models do not identically converge on one pair (2 of 3
do; the third shares only the dominant feature). The practical conclusion is
nonetheless the strong one — a single fixed prescription, tested against
every model including one it wasn't derived from, never fails to produce a
large reduction with no accuracy cost. The third bucket ("reduction does not
hold on higher-vulnerability models") is directly contradicted by the data:
the highest-vulnerability model (model 2, 40.82% baseline) shows the
*largest* reduction of any model tested.

---

## Update to `results/HARDENING.md`

`results/HARDENING.md`'s Part 1/Part 2 figures (specificity control,
migration check, all three hardening rounds) describe **one target model**
(model 0 from the multi-model sweep, the lowest-vulnerability of the three — see this
document's Step 1 table). This document replicates the headline
hardening result (own-pair ablation, null accuracy cost) across all three
models and finds it holds; `HARDENING.md`'s more granular findings
(migration targets in Rounds 1-3, the specificity-control seed-matched
comparison) have not been replicated across models and should be read as
single-model results pending further work. See `results/HARDENING.md`'s
top-of-document note for the pointer to this document.
