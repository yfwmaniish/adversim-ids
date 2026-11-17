# Round-2 review: summary of what changed

Read this first. Details in `STATS.md` (Part A) and `EXPERIMENTS.md` (Part B);
every table in both is backed by a CSV in this directory.

---

## Things that contradict or weaken the paper

### 1. The committed target-model checkpoints do not reproduce on a different machine

This is the most consequential finding and it blocked all of Part B.

With NSL-KDD fetched by the repository's own script, the pinned dependency
versions installed exactly, and preprocessing verified bit-identical against
`results/diagnostics/preprocessing_nslkdd_random.json`, retraining the model-0
full-feature MLP gives JSMA conditional ASR of **25.86%**, not the committed
**14.87%**. Training here is perfectly deterministic and was shown not to depend
on torch version or CPU thread count, so the cause is the platform the committed
checkpoints were trained on, not anything a version pin can fix.

The group statistics survive: the 5-seed mean is 22.16% here against a committed
21.69% on the random split, and 31.10% against 33.24% on KDDTest+. The per-seed
values do not survive, and the rerun spread is about half the committed spread.

**What this weakens:** every sentence that attaches a specific number to a
specific model. "14.87% / 26.51% / 40.82% across three independently trained
models" reads as though those three figures identify three reproducible models.
They do not; they are three draws whose values depend on the machine. The same
applies to the per-model reduction factors 740.7x / 1320.3x / 2033.0x.

**What this supports:** `SELECTION_CRITERION.md` Part 4 already warns that a
per-model reduction factor is good to about a factor of two. That caveat was
right and should be promoted from a footnote to the main text.

### 2. On the random split, no Table VIII Welch result survives Holm correction

Within a single protocol (m = 6), the three results the paper calls "separated"
on the random split move to Holm-adjusted p = 0.112:

| Comparison | Raw Welch p | Holm p (m = 6) | Was | Becomes |
|---|--:|--:|---|---|
| num_root alone, random | 0.0219 | 0.1118 | separated | not significant |
| pair A, random | 0.0241 | 0.1118 | separated | not significant |
| pair B, random | 0.0186 | 0.1118 | separated | not significant |

Benjamini-Hochberg is kinder and keeps all three at q = 0.048, just inside 0.05.
On KDDTest+ the same three conditions survive Holm comfortably (adjusted
p = 0.019) and also survive a paper-wide family of 12.

**What this weakens:** the random-split half of Section VI-B. The claim is not
dead, since Mann-Whitney still clears Holm within protocol and BH clears on both
tests, but "separated" can no longer be asserted on the random split without
naming the correction and the family.

### 3. "no num_root (num_access_files + logged_in)" on KDDTest+ loses its status

Raw p 0.0398 Welch and 0.0317 Mann-Whitney, both below 0.05; Holm-adjusted
0.119 and 0.095. The paper calls this one "weakly separated" / "separated".
After correction it is neither. This matters because it is the row used to argue
`num_root` is necessary, though the argument also rests on the much larger
effect-size gap, which is unaffected.

### 4. The 1080x headline is not pinned down even to an order of magnitude

Four of the five pair-B random ablated seeds produced exactly zero successful
attacks. The entire reduction factor rests on **one successful flow out of 4,979**.

- Bootstrap over seeds: 95% CI [286x, 1525x], and 32.5% of resamples give an
  infinite ratio because the resampled ablated mean is exactly zero.
- Pooled Wilson on sampling alone: [191x, 6119x].

**What this weakens:** quoting 1080x (or 740x / 1320x / 2033x) as a point
estimate. The defensible statement is that the reduction exceeds two orders of
magnitude on the random split, with the exact factor unidentified. The KDDTest+
figure is far better behaved: 32.74x with a bootstrap CI of [14.1x, 191.3x].

### 5. Two committed files disagree on the same number

| Quantity | `SELECTION_CRITERION.md` | `paper_tables.md` Table D | Correct |
|---|--:|--:|--:|
| pair B 5v5 reduction, random | 1084.5x | 1080.06x | **1080.06x** |
| pair B 5v5 reduction, official | 32.6x | 32.74x | **32.74x** |

`SELECTION_CRITERION.md` divides means that had already been rounded to two
decimals (21.69 / 0.02 and 33.24 / 1.02). The review request quotes the
1085x / 32.6x pair, so this should be reconciled before either is used.

### 6. Most Tier-1 features cannot be perturbed realisably at all

All 16 Tier-1 mutable features are binary or integer-valued; none is continuous.
For **8 of the 16**, the entire eps = 0.1 L-infinity budget buys less than half a
raw unit, so projection to the nearest valid value erases the perturbation.
Using the committed mean L-infinity per attack:

| Attack | Mean L-inf | Tier-1 features it can validly change |
|---|--:|--:|
| NES | 0.0086 | 6 of 16 |
| FGSM | 0.1000 | 8 of 16 |
| PGD | 0.1000 | 8 of 16 |
| ZOO | 0.1415 | 9 of 16 |
| JSMA | 0.4654 | 13 of 16 |
| PPO | 0.4830 | 13 of 16 |
| DQN | 0.5534 | 16 of 16 |

**What this weakens:** the reported constrained ASR for the low-magnitude
attacks, which is an upper bound in a way the paper does not currently state.
**What this supports:** the paper's central argument that composition matters
more than count, and specifically the finding that JSMA depends on
`num_root` / `num_access_files`. Those two features have unusually large scaler
spans (7468 and 9), so they are among the few a bounded attack can move at all.

### 7. The accuracy null is reported more confidently than tested

The paper asserts no accuracy cost without running a test. Running one: the
absolute differences are indeed tiny (largest 0.0022), but pair B on the random
split has Cliff's delta -0.76 and Welch p = 0.053, because the baseline accuracy
SD is only 0.0001. The right claim is that the cost is negligible in magnitude,
not that it is undetectable.

---

## Things that got stronger

### Nested-arm monotonicity is robust

Bootstrapping Spearman rho over the subset-draw seeds, rho stays at or above 0.95
in all 40,000 resamples across the four attacks. The claim holds. The one caveat
is that "rho = +1.000" overstates precision for JSMA, which attains exactly 1.0
in only 59.7% of resamples.

### Effect sizes are maximal where they survive

Cliff's delta is exactly -1.00, complete separation, for `num_root` alone, pair A
and pair B on both protocols. These are not marginal effects that happened to
clear a threshold.

### B3 is not blocked on data

The attack-family labels are in the raw files and the DoS / Probe / R2L / U2R
mapping is already committed as `ATTACK_CATEGORIES` in `scripts/fix_accuracy.py`.
It covers every attack type in both partitions with zero unmapped flows,
including the 17 types that appear only in KDDTest+. Nothing had to be guessed.
Note that KDDTest+ holds only 67 U2R flows against 7,458 DoS, so a per-family
recall interval for U2R will be very wide regardless of the result: even perfect
recall on 67 flows has a Wilson lower bound near 94.6%, and a single miss moves
the point estimate by 1.5 percentage points.

---

## A structural limit worth stating in the paper

With n = 5 against n = 5, the smallest possible two-sided Mann-Whitney p-value is
2 / C(10,5) = 0.00794. Four of the twelve Table VIII comparisons sit exactly on
that floor. Holm over a paper-wide family of 12 multiplies it by 12, giving
0.095, so **no Mann-Whitney result in this design can clear a paper-wide Holm
correction, however large the true effect**. Any paper-wide correction therefore
has to rest on the Welch column, or the design needs more than 5 seeds per arm.
This is worth saying explicitly, because a reviewer who applies the correction
themselves will otherwise read the failure as evidence of weak effects.

---

## Suggested wording changes

| Current claim | Suggested replacement |
|---|---|
| "separated" for the random-split rows of Table VIII | "separated before correction; Holm-adjusted p = 0.112 within protocol, BH q = 0.048" |
| "no num_root" is separated on KDDTest+ | "nominally significant, does not survive Holm" |
| "1085x" or "1080x" reduction | "over two orders of magnitude; bootstrap 95% CI [286x, 1525x], driven by a single successful flow in 4,979" |
| "740x, 1320x and 2033x across three models" | keep as reported, add that the ablated mean is shared across all three and the numerator is a single run with no interval |
| "14.87% / 26.51% / 40.82%" | add that these are draws from a distribution and do not reproduce across platforms |
| "no accuracy cost" | "no practically relevant accuracy cost; largest difference 0.0022" |
| constrained ASR figures generally | add that they are an upper bound, since 8 of 16 Tier-1 features cannot be changed realisably within eps = 0.1 |

---

## What is still outstanding

Part A is complete. Part B is blocked on one decision, described at the top of
`EXPERIMENTS.md`: whether to run B1, B2, B3 and B4 steps 2 to 3 against a
baseline re-derived on this machine, accepting that the absolute numbers will not
match the committed ones, or to wait for a run on the original environment.
B5 additionally needs a go-ahead on PPO cost.
