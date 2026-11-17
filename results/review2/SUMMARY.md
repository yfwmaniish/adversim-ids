# Round-2 review: summary of what changed

Read this first. Details in `STATS.md` (Part A, statistics from committed data)
and `EXPERIMENTS.md` (Part B, new experiments). Every table in both is backed by
a CSV in this directory, and both files are generated from those CSVs by
`scripts/review2_render_stats_md.py` and
`scripts/review2_render_experiments_md.py`, so no number in them is hand-typed.

**No committed number was changed.** All 12 Table VIII p-values and reduction
factors were recomputed from the per-seed CSVs and reproduce
`table_d_5seed_baseline_comparison.csv` exactly.

**One caveat governs all of Part B.** This machine does not reproduce the
committed target-model checkpoints (finding 2 below). Every Part B comparison is
measured against a 5-seed baseline re-derived here, so its absolute numbers are
not drop-in replacements for committed ones. The comparisons are internally
valid, because baseline and ablated arms are trained in the same environment.

---

## Results that contradict or materially qualify the paper

### 1. PPO's attack dominance is substantially an artefact of an unmatched budget

`IDSGym`'s `perturbation_budget=0.1` is a **per-step** action bound with
`max_steps=100`. The RL attacks were therefore never constrained to 0.1 overall:
they measure mean L-infinity 0.27 to 0.59 against the 0.10 that FGSM and PGD are
held to. The paper's attack comparison is between attacks under different
constraints.

Re-running every attack under matched budgets gives three comparisons that
disagree, and the disagreement is the finding. Conditional ASR, random / KDDTest+:

| Comparison | PPO | FGSM | PGD |
|---|--:|--:|--:|
| as reported, unmatched | 100.0% / 100.0% | 4.95% / 18.86% | 4.95% / 16.86% |
| matched at a strict bound of 0.1 | 1.21% / 13.34% | 4.95% / 18.86% | 4.95% / 16.86% |
| matched at PPO's own mean L-infinity | 100.0% / 100.0% | 39.39% / 38.86% | 29.39% / 38.86% |

Under a strict identical per-flow bound, **PPO falls below both gradient attacks
on both protocols**. Given a comparable average budget it is still clearly
ahead. The honest statement is that PPO's lead is substantially, but not
entirely, a budget artefact, and the paper must say which constraint it means.
The second comparison is not perfectly clean either: PPO's perturbation is
heterogeneous across flows (mean 0.27, max 0.70 on KDDTest+) while FGSM and PGD
are capped uniformly.

Caveat stated rather than hidden: the clipped agents were retrained under the
tighter cap at the same 150k (PPO) and 50k (DQN) timesteps, so part of their
weaker showing may be optimisation difficulty. The clipped DQN does not saturate
its budget (mean L-infinity 0.048 and 0.057 of the 0.1 available).
Sources: `b5_matched_random.csv`, `b5_matched_official.csv`.

### 2. The committed target-model checkpoints do not reproduce on another machine

With NSL-KDD fetched by the repository's own script, the pinned dependency
versions installed exactly, and preprocessing verified bit-identical against
`results/diagnostics/preprocessing_nslkdd_random.json`, retraining the model-0
full-feature MLP gives JSMA conditional ASR of **25.86%**, not the committed
**14.87%**. Training here is perfectly deterministic and was shown not to depend
on torch version (2.12.0 and 2.13.0 identical) or CPU thread count (1/2/4/8/12
identical), so the cause is the platform the committed checkpoints were trained
on, not anything a version pin can fix.

Group statistics survive: the 5-seed mean is 22.16% here against a committed
21.69% on the random split, and 31.10% against 33.24% on KDDTest+. Per-seed
values do not, and the rerun spread is about half the committed spread.

**What this weakens:** every sentence attaching a specific number to a specific
model. "14.87% / 26.51% / 40.82% across three independently trained models" reads
as though those figures identify three reproducible models. They are three draws
whose values depend on the machine. Same for 740.7x / 1320.3x / 2033.0x.

**What this supports:** `SELECTION_CRITERION.md` Part 4 already warns a per-model
reduction factor is good to about a factor of two. That caveat was right and
should be promoted from a footnote to the main text.

### 3. On the random split, no Table VIII Welch result survives Holm correction

Within a single protocol (m = 6), the three results the paper calls "separated"
on the random split move to Holm-adjusted p = 0.112:

| Comparison | Raw Welch p | Holm p (m = 6) | Was | Becomes |
|---|--:|--:|---|---|
| num_root alone, random | 0.0219 | 0.1118 | separated | not significant |
| pair A, random | 0.0241 | 0.1118 | separated | not significant |
| pair B, random | 0.0186 | 0.1118 | separated | not significant |

Benjamini-Hochberg keeps all three at q = 0.048, just inside 0.05. On KDDTest+
the same three conditions survive Holm comfortably (adjusted p = 0.019) and also
survive a paper-wide family of 12.

**What this weakens:** the random-split half of Section VI-B. The claim is not
dead, since Mann-Whitney still clears Holm within protocol and BH clears on both
tests, but "separated" cannot be asserted on the random split without naming the
correction and the family.

### 4. "no num_root (num_access_files + logged_in)" on KDDTest+ loses its status

Raw p 0.0398 Welch and 0.0317 Mann-Whitney, both below 0.05; Holm-adjusted 0.119
and 0.095. The paper calls this one "weakly separated" / "separated". After
correction it is neither. This matters because it is the row used to argue
`num_root` is necessary, though that argument also rests on the much larger
effect-size gap, which is unaffected.

### 5. The 1080x headline is not pinned down even to an order of magnitude

Four of the five pair-B random ablated seeds produced exactly zero successful
attacks. The entire reduction factor rests on **one successful flow out of 4,979**.

- Bootstrap over seeds: 95% CI [286x, 1525x], with 32.5% of resamples infinite.
- Pooled Wilson on sampling alone: [191x, 6119x].
- **B1 independently confirms the instability.** Re-running the same ablation
  here gives 6 successes instead of 1, moving the factor from 1080x to 184x
  without changing anything anyone would call a different result.

**What this weakens:** quoting 1080x (or 740x / 1320x / 2033x) as a point
estimate. The defensible statement is that the reduction exceeds two orders of
magnitude on the random split, with the exact factor unidentified. KDDTest+ is
far better behaved: 32.74x, bootstrap CI [14.1x, 191.3x], and B1 reproduces it
at 25.77x with the committed value inside the interval.

### 6. The hardening does not transfer to non-content features at all

Repeating the whole procedure with the candidate pool restricted to the six
transport-property Tier 1 features (`duration`, `src_bytes`, `dst_bytes`,
`land`, `wrong_fragment`, `urgent`) produces no hardening on either protocol.

| Protocol | Baseline | Best transport ablation | Best reduction | Committed host-content figure |
|---|--:|---|--:|--:|
| random | 22.16% | `dst_bytes`, 23.33% | **0.95x** | 1080.06x |
| KDDTest+ | 31.10% | `urgent`, 24.11% | **1.29x** | 32.74x |

On the random split all nine ablations leave the model *more* vulnerable than
the baseline, and on KDDTest+ all three pairs do: the expected direction when
you delete features the detector was using without removing anything the
attacker depends on. One of 18 comparisons is below 0.05 raw (the harmful
`dst_bytes+urgent` pair, Welch 0.0278, MWU 0.0159) and neither survives Holm
within its family of 9 (0.250 and 0.143), so the harm is unproven. The null on
hardening needs no test; it is in the point estimates.

The mass figures explain it: transport features carry 1.41% of Tier-1 JSMA
perturbation mass on the random split and 6.18% on KDDTest+.

**What this weakens:** any framing of the hardening result as a general property
of intrusion detection. It is specific to KDD-era host-content features recorded
by an audit subsystem.

### 7. Conditional ASR is an upper bound, and by an attack-dependent margin

All 16 Tier-1 mutable features are binary or integer-valued; none is continuous.
For **8 of the 16**, the entire eps = 0.1 budget buys less than half a raw unit,
so projection to the nearest valid value erases the perturbation. Measured
directly: 100% of FGSM and PGD adversarial examples and 97.5% of JSMA's are
off-domain before projection.

Projecting them back costs between 0 and 12% of conditional ASR on nine of the
ten attack and protocol combinations. The single outlier is JSMA on the random
split, which loses 31.2%; the same attack on KDDTest+ loses 2.7%. **That is one
outlier, not a pattern**, and it should not be written up as sparse attacks
being fragile. A domain-by-domain decomposition shows neither binary snapping
(15.2%) nor integer rounding (18.4%) dominates for that outlier; they compound.

The attack ordering mostly survives projection: JSMA remains strongest on both
protocols, and only the three near-tied middle attacks on the random split
reorder.

### 8. Two committed files disagree on the same number

| Quantity | `SELECTION_CRITERION.md` | `paper_tables.md` Table D | Correct |
|---|--:|--:|--:|
| pair B 5v5 reduction, random | 1084.5x | 1080.06x | **1080.06x** |
| pair B 5v5 reduction, official | 32.6x | 32.74x | **32.74x** |

`SELECTION_CRITERION.md` divides means already rounded to two decimals. The
review request quotes the 1085x / 32.6x pair, so this needs reconciling before
either is used.

### 9. The accuracy null is reported more confidently than tested

The paper asserts no accuracy cost without running a test. Running one: absolute
differences are tiny (largest 0.0022), but pair B on the random split has
Cliff's delta -0.76 and Welch p = 0.053, because the baseline accuracy SD is only
0.0001. The right claim is that the cost is negligible in magnitude, not that it
is undetectable.

---

## Results that support or strengthen the paper

### The selection-leakage objection does not hold

Repeating the paper's own selection procedure on a partition disjoint from every
evaluation set (paper-train split again at seed 1337, scaler refitted on
sel_train alone, paper_test and KDDTest+ never touched) shortlists `num_root`,
`num_access_files`, `su_attempted` and selects **the same pair the paper
reports**. On sel_val that pair drives conditional ASR to exactly 0.000% across
all five seeds. The choice of those two features is not an artefact of selecting
on the data the effect was then measured on. Source: `b1_selection_outcome.csv`.

### The hardening costs no recall on any attack family

Measured on all 22,544 KDDTest+ flows, three baseline target models against the
recommended ablation at five seeds:

| Family | Flows | Baseline | Ablated | Change |
|---|--:|--:|--:|--:|
| DoS | 7,458 | 85.68% | 85.16% | -0.52 pp |
| Probe | 2,421 | 86.09% | 85.96% | -0.13 pp |
| R2L | 2,887 | 12.72% | 13.38% | +0.65 pp |
| U2R | 67 | 36.82% | 38.51% | +1.69 pp |
| normal (FPR) | 9,711 | 3.05% | 3.12% | +0.06 pp |

Every change is inside the baseline's own across-model spread, so "no accuracy
cost" holds at family granularity and not only in aggregate. The result worth
stating is U2R: `num_root` is exactly the feature a reader expects a
privilege-escalation detector to rely on, and removing it does not reduce U2R
recall. With 67 U2R flows the Wilson interval is 22.6 pp wide against 1.6 pp for
DoS, so report this as "no measurable loss", not as an improvement.

### The RL attacks' query efficiency is understated

Independently of the budget question in finding 1, PPO reaches 100% conditional
ASR in 334 queries per flow on the random split and 344 on KDDTest+, while NES
reaches 5.56% and 22.00% in 18,955 and 11,379 queries. That is 33 to 57 times
the queries for a fraction of the result, and it is a defensible claim the paper
currently does not make strongly enough.

### Conditional ASR is the right primary metric

ZOO on KDDTest+ records 29.92% raw ASR against 0.63% conditional, because nearly
all its apparent successes are flows the model never detected. That gap is the
clearest argument in the data for the paper's choice of denominator.

### Nested-arm monotonicity is robust

Bootstrapping Spearman rho over the subset-draw seeds, rho stays at or above 0.95
in all 40,000 resamples across the four attacks. The one caveat is that
"rho = +1.000" overstates precision for JSMA, which attains exactly 1.0 in only
59.7% of resamples.

### Effect sizes are maximal where they survive

Cliff's delta is exactly -1.00, complete separation, for `num_root` alone, pair A
and pair B on both protocols. These are not marginal effects that happened to
clear a threshold.

---

## A structural limit worth stating in the paper

With n = 5 against n = 5, the smallest possible two-sided Mann-Whitney p-value is
2 / C(10,5) = 0.00794. Four of the twelve Table VIII comparisons sit exactly on
that floor. Holm over a paper-wide family of 12 multiplies it by 12, giving
0.095, so **no Mann-Whitney result in this design can clear a paper-wide Holm
correction, however large the true effect**. Any paper-wide correction therefore
has to rest on the Welch column, or the design needs more than 5 seeds per arm.
Worth saying explicitly, because a reviewer who applies the correction will
otherwise read the failure as evidence of weak effects.

---

## Suggested wording changes

| Current claim | Suggested replacement |
|---|---|
| "separated" for the random-split rows of Table VIII | "separated before correction; Holm-adjusted p = 0.112 within protocol, BH q = 0.048" |
| "no num_root" is separated on KDDTest+ | "nominally significant, does not survive Holm" |
| "1085x" or "1080x" reduction | "over two orders of magnitude; bootstrap 95% CI [286x, 1525x], driven by a single successful flow in 4,979, and 184x on an independent rerun" |
| "740x, 1320x and 2033x across three models" | keep as reported, add that the ablated mean is shared across all three and the numerator is a single run with no interval |
| "14.87% / 26.51% / 40.82%" | add that these are draws from a distribution and do not reproduce across platforms |
| "no accuracy cost" | "no practically relevant accuracy cost; largest difference 0.0022, and no attack family loses recall" |
| feature hardening generally | add that the effect is specific to host-content features; a transport-only pool gives at most 1.29x |
| constrained ASR figures generally | add that they are an upper bound: 8 of 16 Tier-1 features cannot be changed realisably within eps = 0.1, and projection costs 0 to 31% depending on attack |
| PPO is the strongest attack | state the budget: PPO leads at its own mean L-infinity but falls below FGSM and PGD under a strict identical bound of 0.1 |
| RL attack contribution | add the query-efficiency comparison, which is the clearest RL advantage in the data |

---

## What was not done

- **B6 (tree-vote geometry): not started.** It was conditioned on B1 to B5
  finishing quickly, which they did not, and half of it needs CICIDS2017, which
  is not in this working copy (only NSL-KDD is fetched). Running it would need
  the CICIDS2017 download and preprocessing, a Random Forest target, and a
  CICIDS PPO retrain. Say the word and it can be scheduled as its own job.
- **Reviewer points 2 and 3**: out of scope per your instruction; you are
  answering those as future work.
