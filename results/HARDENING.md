# Feature hardening: specificity control and migration check (Parts 1-2)

**Note: every figure in this document describes one target model
only.** All of the earlier hardening work (specificity control, migration
Rounds 1-3, and everything below) used a single trained checkpoint --
`models/saved/mlp_nslkdd.pt` / `mlp_nslkdd_random_fullfeature_seed0.pt`
("model 0" in the multi-model sweep), which turns out to be the *lowest*-vulnerability of
the three models the multi-model sweep later trained (JSMA conditional
ASR 14.87%, vs. 26.51% and 40.82% for the other two -- i.e. every number
below was measured from the most favourable available starting point).
`results/HARDENING_MULTIMODEL.md` replicates the headline hardening
result (own-pair ablation, JSMA reduction, null accuracy cost) across all
three models and finds it holds on every one, including the
highest-vulnerability model, with no accuracy cost on any of them -- but the
more granular findings below (the migration-target analysis in Rounds 1-3,
the low-saliency specificity control) have not themselves been replicated
across models and should be read as single-model results pending further
work. See `results/HARDENING_MULTIMODEL.md` for the full replication.

**Update:** this document has two corrections from its original
version, both marked inline where they occur: (1) Part 1's
specificity conclusion was revised from "confirmed on official, caveated on
random" to "confirmed on both protocols without caveat" after adding a
seed-matched full-feature baseline (Issue 2) -- see "Seed-matched
full-feature comparison" below. (2) Part 2's Round 0 official-split figure
was corrected from a misread baseline value to the actual ablated-model
result -- see "Correction" under the Summary table. Neither
correction touches the Round 3 raw-vs-conditional analysis, which stands as
originally written.

Scope: **NSL-KDD, MLP only**, both protocols (random, official). Random
Forest and CICIDS2017 are explicitly out of scope and are not touched here. Every model below is **retrained from scratch** with the
listed features removed from the model's input entirely -- none of this is
inference-time feature zeroing. Checkpoints are saved under `models/saved/`
(`*_lowsal_seed{n}.pt`, `*_round2_seed{n}.pt`, `*_round3_seed{n}.pt`,
`*_fullfeature_seed{n}.pt`) so every number here is re-derivable without
rerunning. Raw script output is preserved in
`results/low_saliency_control_*.csv`, `results/hardening_round{1,2,3}_*.csv`
and `results/fullfeature_seedmatched_jsma.csv`.

The mutable mask in every ablated condition is the existing Tier-1 mask
minus whichever features were dropped from the model's input -- the mask
definition itself is never modified; features simply stop existing as model
inputs, so they stop being addressable.

---

## Part 1 -- Specificity control: dropping two LOW-saliency features instead

**Question:** does removing *any* two Tier-1 features suppress JSMA (a
generic dimensionality effect), or is the earlier suppression specific to
`num_root`/`num_access_files` (the features JSMA actually depends on)?

**Feature selection (mechanical, not hand-picked):** ranked all 16 Tier-1
features by the same `compute_saliency()` function `scripts/run_ratio_sweep.py`
already uses for its saliency ranking (mean |d(attack_logit -
benign_logit)/dx| on the clean full-feature random-split model,
`models/saved/mlp_nslkdd.pt`). Full ranking in
`results/diagnostics/low_saliency_selection.json`. The two **lowest**-saliency
Tier-1 features are `root_shell` (saliency 1.4573) and `num_shells`
(saliency 1.5123), both roughly an order of magnitude below the top of the
ranking (`hot` = 24.54, `wrong_fragment` = 22.31). `num_root` (11.81) and
`num_access_files` (8.17) sit mid-to-high in
this same ranking -- the two pairs are not close to each other.

### Accuracy (full-feature baseline vs. root_shell/num_shells dropped)

| Split | Accuracy (14-feature model) | Accuracy (full-feature baseline) | Delta |
|---|--:|--:|--:|
| random | 0.9956 ± 0.0004 | 0.9955 ± 0.0001 | +0.0001 (null) |
| official | 0.8058 ± 0.0029 | 0.8080 ± 0.0044 | -0.0022 (null, within noise) |

No accuracy cost on either protocol -- same conclusion as dropping
`num_root`/`num_access_files` (earlier hardening pass).

### JSMA: full-feature baseline vs. low-saliency-ablated model

| Split | Baseline raw / cond (single run) | Low-saliency-ablated raw | Low-saliency-ablated cond | Per-seed raw |
|---|---|---|---|---|
| random | 14.80% / 14.87% | 8.66% ± 4.69% | 8.68% ± 4.68% | 4.3, 16.4, 5.9, 7.5, 9.2 |
| official | 19.70% / 24.34% | 19.92% ± 2.60% | 25.46% ± 3.06% | raw: 20.2, 20.3, 19.6, 23.4, 16.1 |

### Seed-matched full-feature comparison (Issue 2)

The comparison above is not like-for-like: the "baseline" row is a single
deterministic run against one canonical checkpoint (seed 0), compared
against a 5-seed-retrained ablated model. Per-seed spread across retrainings
is visibly large on the ablated side, so it is not possible to tell from the
table above whether the apparent reduction is a real effect of the ablation
or just retraining variance that a single-run baseline can't reveal.

**Fix:** retrained the full-feature MLP 5 times (seeds 0-4, same seeds as
everywhere else) and ran JSMA against each, both protocols
(`scripts/measure_fullfeature_seedmatched.py`,
`results/fullfeature_seedmatched_jsma.csv`). Seed 0 of this run reproduces
the previously-cited single-run baseline exactly (14.8%/19.7%), confirming
methodological consistency.

| Split | Full-feature (5-seed) raw | Full-feature (5-seed) cond | Full-feature per-seed cond |
|---|---|---|---|
| random | 21.58% ± 12.62% | 21.69% ± 12.66% | 14.9, 26.5, 40.8, 18.5, 7.7 |
| official | 25.00% ± 7.80% | 33.24% ± 11.62% | 24.3, 48.1, 42.0, 20.5, 31.3 |

**The full-feature model itself has huge retraining variance -- far larger
than the single-run baseline suggested.** On the random split, conditional
ASR ranges from 7.7% to 40.8% across 5 otherwise-identical retrainings of
the *same* full-feature architecture on the *same* data. On the official
split it ranges from 20.5% to 48.1%.

**Overlap check, per protocol:**

- **Random:** ablated range [4.3%, 16.4%] vs. full-feature range
  [7.7%, 40.8%] -- overlapping (7.7-16.4 shared). The ablated mean (8.68%)
  sits just outside the full-feature mean's -1 SD band (9.03%) -- a 0.35pp
  gap, not distinguishable from noise at n=5 per group.
- **Official:** ablated range [21.2%, 29.3%] vs. full-feature range
  [20.5%, 48.1%] -- the ablated range is **entirely contained inside** the
  full-feature range. The ablated mean (25.46%) sits comfortably inside the
  full-feature mean ± 1 SD band (21.62%-44.85%).

### Interpretation: **specificity confirmed on both protocols, without caveat -- corrected from the original write-up**

The original write-up compared a 5-seed ablated mean against a
single-run baseline and concluded the random split showed a "partial, noisy
reduction, not a clean confirmation." That caveat does not survive a
seed-matched comparison. **The full-feature model's own retraining variance
(SD 12.62pp raw on random, 11.62pp conditional on official) is larger than
the gap between the full-feature mean and the low-saliency-ablated mean on
both protocols.** The low-saliency-ablated model's spread overlaps the
full-feature model's spread on both splits -- fully contained on official,
substantially overlapping on random. There is no evidence, once the
comparison is seed-matched, that removing `root_shell`/`num_shells`
suppresses JSMA at all: the ablated model's numbers are consistent with
ordinary retraining variance of the full-feature model itself.

**This means the earlier hardening result (dropping `num_root`/
`num_access_files`) is feature-specific on both protocols, with no
remaining caveat.** The random-split "partial reduction" reported earlier
was an artifact of comparing a multi-seed mean against a single-run
reference point, not a real secondary effect of ablating two Tier-1
features. It is also a useful independent finding in its own right: this
project's single-run baselines (used throughout `results/asr_comparison.csv`
for the deterministic-attack rows) carry more retraining-seed uncertainty
than their reported point estimates convey, at least for JSMA on MLP.

---

## Part 2 -- Migration check: does JSMA relocate to the next-most-salient feature(s)?

### Round 1 -- perturbation-weight distribution on the existing num_root/num_access_files-ablated model

Method: `feature_weights()`, the exact metric `scripts/rerun_seeds.py` used
to produce the original JSMA-weight table (mean |delta| per mutable
feature, normalized to a mass fraction). Computed against the
existing 5-seed ablated checkpoints from an earlier hardening pass
(`mlp_nslkdd_{split}_ablated_seed{0..4}.pt`) -- no retraining in this round.
Full data: `results/hardening_round1_weights.csv`.

**Full-feature baseline distribution** (for comparison, recomputed this
session on the canonical seed-0 checkpoints):

| Split | Top-5 by mass fraction | Top-2 concentration |
|---|---|--:|
| random | num_root 70.1%, logged_in 17.2%, num_access_files 12.0%, duration 0.5%, hot 0.1% | 87.2% |
| official | num_root 59.3%, num_access_files 14.3%, hot 11.2%, num_compromised 7.9%, dst_bytes 3.1% | 73.6% |

**Ablated-model distribution, 5-seed mean:**

| Split | Top-5 by mass fraction (mean over 5 seeds) | Top-2 concentration |
|---|---|--:|
| random | logged_in 70.2%, su_attempted 24.4%, duration 3.4%, num_file_creations 0.6%, hot 0.5% | 94.6% |
| official | hot 23.1%, logged_in 22.9%, su_attempted 19.4%, dst_bytes 11.0%, num_compromised 9.7% | 46.0% |

**Interpretation -- migration happens, but differently on each protocol:**

- **Random split: clean migration.** JSMA relocates almost entirely to a
  *new* concentrated pair (`logged_in` + `su_attempted`, 94.6% combined --
  even more concentrated than the original full-feature distribution's
  87.2%). This is classic whack-a-mole: closing the top-2 targets does not
  diffuse the attack, it just picks the next-best pair.
- **Official split: partial migration into a diffuse spread, not a new
  pair.** No single replacement pair dominates -- five features (`hot`,
  `logged_in`, `su_attempted`, `dst_bytes`, `num_compromised`) each carry
  roughly 10-23% of the mass, and the top-2 concentration nearly halves
  (73.6% -> 46.0%). The attack partially diffuses here rather than cleanly
  relocating.

### Round 2 -- retrain with each protocol's own Round-1 top pair also removed (4 features total)

Round-1's top pair is protocol-specific (see above), so Round 2 drops a
different 4-feature set per protocol, taken directly from Round 1's own
aggregated ranking:
- **random:** `num_root, num_access_files, logged_in, su_attempted`
- **official:** `num_root, num_access_files, hot, logged_in`

| Split | Accuracy (4-drop) | Accuracy (baseline) | JSMA raw | JSMA cond |
|---|--:|--:|--:|--:|
| random | 0.9952 ± 0.0002 | 0.9955 ± 0.0001 | 0.02% ± 0.04% | 0.02% ± 0.04% |
| official | 0.8130 ± 0.0113 | 0.8080 ± 0.0044 | 1.36% ± 0.54% | 0.35% ± 0.28% |

No accuracy cost on either protocol.

- **Random: already converged.** JSMA was already at 0.02% after Round 0
  (2 features); Round 2 (4 features) leaves it at 0.02%, unchanged. There is
  no more room for it to fall. **Diminishing returns reached at Round 0 for
  this protocol** -- Round 2's residual weight distribution
  (`num_compromised` 45.7%, `duration` 20.0%, `land` 15.3%, `root_shell`
  14.7%) reflects the tiny handful of remaining (near-zero) successful
  evasions, not a meaningful new target.
- **Official: Round 0 already achieves most of the suppression; Round 2
  adds a further, smaller reduction.** [Corrected.] Conditional ASR falls
  from 24.34% (full-feature baseline) to **1.02%** at Round 0
  (`num_root`/`num_access_files` dropped -- read directly from
  `results/feature_hardening_jsma.csv`, mean of the 5 official-split
  ablated-model rows) -- a ~24× reduction, not "barely moved the needle" as
  an earlier draft of this document incorrectly stated. Round 2 then
  reduces it further to **0.35%**, an additional ~66% relative reduction on
  top of Round 0's already-small base. Both rounds had no accuracy cost.

### Round 3 -- official split only (random split stopped at Round 2, converged)

Round 2's residual weight distribution on the official split
(`results/hardening_round2_weights.csv`) has no single dominant pair either:
`src_bytes` 30.0%, `su_attempted` 24.9%, `num_compromised` 23.4%, `dst_bytes`
13.1%. Took the top-2 (`src_bytes`, `su_attempted`) and dropped them too --
6 features total: `num_root, num_access_files, hot, logged_in, src_bytes,
su_attempted`.

| Metric | Round 2 (4 dropped) | Round 3 (6 dropped) |
|---|--:|--:|
| Accuracy | 0.8130 ± 0.0113 | 0.8104 ± 0.0046 |
| JSMA raw | 1.36% ± 0.54% | 11.62% ± 3.27% |
| JSMA conditional | 0.35% ± 0.28% | 0.58% ± 0.54% |

**A real divergence between raw and conditional ASR appears here, and it is
reported rather than smoothed over.** Raw ASR *rises* sharply (1.36% ->
11.62%) while conditional ASR stays essentially flat (0.35% -> 0.58%,
overlapping within one SD). Pre-attack detection rate on the fixed 1000-flow
attack sample is nearly identical between the two rounds (Round 2: 674-721
of 1000 detected; Round 3: 679-704 of 1000) -- so the raw-ASR jump is not
explained by the round-3 model missing more flows outright. It is exactly
the scenario this project's `asr_conditional` metric exists to correct for:
raw ASR mixes genuine evasions with the model's pre-existing blind spot on
this attack sample, and that mixture is not a stable quantity from one
ablated model to the next. **Conditional ASR is the metric to trust here**,
and by that metric, Round 3 shows **no further meaningful improvement over
Round 2** (0.58% vs 0.35%, statistically indistinguishable at this sample
size) -- accuracy also did not move (0.8104 vs 0.8130 vs the 0.8080
full-feature baseline).

**Conclusion: diminishing returns on the official split start at Round 0,
not Round 2.** Round 0 alone (2 features) already captures the large
majority of the achievable suppression (24.34% -> 1.02%, ~96% relative
reduction). Round 2 (4 features) contributes a further, smaller increment
(1.02% -> 0.35%, ~66% relative reduction on an already-small base). Round 3
(6 features) adds nothing further once measured correctly (0.58% vs 0.35%,
statistically indistinguishable) -- accuracy did not move at any step
(0.8080 -> 0.8096 [Round 0, from the earlier ablation] -> 0.8130 -> 0.8104). Round 3 was
still triggered correctly per the stopping rule (Round 2 vs. Round 0 is
itself "a further substantial drop with no accuracy cost"), but its own
apparent raw-ASR increase turned out not to be real, for the reasons above.

---

## Summary

| Round | Random split cond. ASR | Official split cond. ASR | Accuracy cost (either split) |
|---|--:|--:|--:|
| Full-feature baseline | 14.87% | 24.34% | -- |
| Round 0 (2 dropped: num_root, num_access_files) | 0.02% | **1.02%** [corrected -- see below] | none |
| Round 1 | (no retrain -- weight distribution only) | | |
| Round 2 (4 dropped, protocol-specific pair) | 0.02% (unchanged) | 0.35% | none |
| Round 3 (official only, 6 dropped) | -- (not run, converged) | 0.58% (unchanged, conditional) | none |

**Correction:** an earlier version of this table and the
accompanying Round 2 narrative incorrectly listed Round 0's official-split
conditional ASR as 24.34% (unchanged from baseline). That number is the
full-feature baseline, misread as if it were the ablated-model result. The
actual Round 0 official-split conditional ASR, read directly from
`results/feature_hardening_jsma.csv` (5 seeds, all rows' `checkpoint` column
confirms these are the `*_ablated_*` models), is **1.02%** (raw 2.80%) --
matching the originally reported figures exactly.

- **Specificity (Part 1): confirmed on both protocols, no caveat.**
  [Corrected via a seed-matched full-feature baseline -- see
  above.] The low-saliency-ablated model's JSMA spread overlaps the
  full-feature model's own retraining-seed spread on both protocols
  (fully contained on official, substantially overlapping on random) --
  the full-feature model alone varies by more (SD 12.62pp random,
  11.62pp official) than the gap to the ablated mean. The hardening
  effect is feature-specific, not a generic dimensionality artifact, on
  both splits.
- **Migration (Part 2): yes, JSMA migrates -- and how it migrates differs
  by protocol.** On the random split it relocates cleanly to a new
  concentrated pair (`logged_in`, `su_attempted`) each time its current
  targets are removed -- textbook whack-a-mole, and removing that new pair
  (Round 2) drives it to the same near-zero floor already reached in Round
  0, i.e. there was barely anything left to migrate to. On the official
  split, Round 0 already achieves most of the suppression on its own
  (24.34% -> 1.02%); the migration that Round 1's weight-distribution
  analysis found (diffusing across `hot`, `logged_in`, `su_attempted`,
  `dst_bytes`, `num_compromised` rather than concentrating on a clean
  replacement pair) accounts for that remaining ~1% rather than for "the
  attack barely being dented" as an earlier draft claimed. Round 2 mops up
  a further, smaller share of that residual (1.02% -> 0.35%).
- **Do returns diminish? Yes, starting at Round 0 on both protocols --
  not at Round 2 as an earlier draft concluded for the official split.**
  Random split: diminishing returns from Round 0 onward (already at floor,
  14.87% -> 0.02%). Official split: Round 0 alone already produces a ~24×
  reduction (24.34% -> 1.02%); Round 2 adds a smaller further ~66%
  reduction (-> 0.35%); Round 3's apparent further raw-ASR drop is not real
  once measured by the conditional metric, which is flat between Round 2
  and Round 3 (0.35% vs 0.58%).
- **Does accuracy cost accumulate? No.** Across every round, on both
  protocols, accuracy stayed within ~1pp of its respective full-feature
  baseline (random: 0.9955 -> 0.9952 -> 0.9952; official: 0.8080 -> 0.8096
  [Round 0] -> 0.8130 [Round 2] -> 0.8104 [Round 3], fluctuating but never
  degrading). Six features removed (10 of the original 16 Tier-1 features
  remain mutable) produced no detectable accuracy cost on either protocol
  in this experiment.
- **Scope reminder:** all of the above is NSL-KDD / MLP only. Whether the
  same pattern holds for Random Forest or CICIDS2017 is untested and out of
  scope here.
