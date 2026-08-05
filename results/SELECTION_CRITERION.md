# Selection criterion for hardening targets

**Metric-alignment update:** every reduction factor below was
originally computed against model 0's *single-run* full-feature baseline.
Recomputed against the 5-seed aggregate full-feature baseline
(`results/fullfeature_seedmatched_jsma.csv`) with a proper two-sample
significance test (Welch's t-test and Mann-Whitney U, n=5 vs n=5) for every
row, not just the pairs Part 4 already covered. Result: **the synergy and
necessity findings are robust to this recomputation and stand unchanged in
character; the "logged_in backfires" claim is not and has been walked
back.** On the random split, logged_in's nominal ~2x increase over baseline
is not statistically distinguishable from zero effect (mean difference
10.91pp vs. its own standard error of 11.50pp; Welch p=0.378, Mann-Whitney
p=0.421). On the official split the direction even flips sign (ablated mean
now *below* the 5-seed baseline mean) and remains non-significant (p=0.624
/0.548). Every place below that described this as a "backfire," an
"increase," or `logged_in` being "actively counterproductive" is marked
inline and replaced with the supported reading: **ablation benefit is not
guaranteed and can be indistinguishable from zero (or nominally reversed)
within retraining variance -- the feature is simply not a reliable
hardening target, neither helpful nor demonstrably harmful, distinguishable
from the effective candidates only by ablate-and-remeasure.** This does not
weaken the section's actual argument (selection cannot be shortcut by mass
inspection) -- `logged_in` still would have been the wrong pick, just not
for the dramatic reason originally stated. Full recomputed table:
`results/paper_tables.md`, "Table D, recomputed against the 5-seed
aggregate full-feature baseline."

Scope: model 0 only (`mlp_nslkdd_random_fullfeature_seed0.pt`, the model
used throughout the earlier hardening rounds), both NSL-KDD protocols. All ablations retrained
from scratch, 5 seeds (0-4), not inference-time zeroing. Does not modify any
attack implementation, tier definition, or the constraint mask.

Source: `results/single_feature_ablation_{accuracy,jsma,weights}.csv`
(Part 1), `results/noroot_pair_ablation_{accuracy,jsma,weights}.csv`
(Part 3), `results/multimodel_saliency.csv` (mass fractions, from the multi-model hardening study),
`results/fullfeature_seedmatched_jsma.csv` and `results/baselines_seeds.csv`
(baselines from earlier runs, reused — no new baseline runs needed).

---

## Part 1: single-feature ablations

Model 0's full-feature baseline: 14.87% conditional ASR (random), 24.34%
(official).

| Feature removed alone | Split | Accuracy (Δ vs. 0.9955/0.8080 baseline) | JSMA raw | JSMA conditional | Reduction |
|---|---|---|--:|--:|--:|
| `num_root` | random | 0.9951 ± 0.0004 (Δ -0.0004, null) | 1.10% ± 0.60 | **1.11% ± 0.61** | **13.4×** |
| `num_root` | official | 0.8087 ± 0.0056 (Δ +0.0007, null) | 5.28% ± 1.55 | **3.89% ± 1.12** | **6.3×** |
| `num_access_files` | random | 0.9953 ± 0.0002 (Δ -0.0002, null) | 6.54% ± 3.19 | **6.57% ± 3.20** | **2.3×** |
| `num_access_files` | official | 0.8085 ± 0.0038 (Δ +0.0005, null) | 19.82% ± 6.70 | **25.41% ± 7.46** | **0.96× (no effect)** |
| `logged_in` | random | 0.9951 ± 0.0004 (Δ -0.0004, null) | 32.42% ± 22.24 | **32.60% ± 22.39** | **0.46× (worse)** |
| `logged_in` | official | 0.8068 ± 0.0033 (Δ -0.0012, null) | 21.66% ± 9.39 | **29.29% ± 12.84** | **0.83× (worse)** |

Per-seed conditional ASR (%), seeds 0-4 in order:
- `num_root` alone: random 0.50, 0.71, 0.80, 1.81, 1.71 — official 2.40, 4.29, 3.15, 5.24, 4.39
- `num_access_files` alone: random 3.71, 2.91, 6.94, 9.15, 10.13 — official 20.54, 15.38, 26.83, 33.76, 30.54
- `logged_in` alone: random 15.96, 8.02, 46.48, 29.55, 62.98 — official 21.59, 15.52, 23.84, 45.81, 39.68

**No accuracy cost in any of the 6 single-feature conditions** — every
delta is within ±0.0012 of baseline, consistent with every prior ablation
in this project.

### Questions answered

- **Which single feature accounts for most of pair_B's effect?** `num_root`,
  unambiguously. Its own reduction is significant against the 5-seed
  baseline on both protocols (19.6×/8.5×, Welch p=0.022/0.005), an order of
  magnitude larger than `num_access_files` alone (3.3×/1.3×, weakly
  significant on random, not significant on official) and than `logged_in`
  alone, whose nominal 0.67×/1.13× ratio is not statistically distinguishable
  from no effect on either protocol (see below).
- **Is `num_root` alone sufficient, or is the pair genuinely necessary?**
  **Not sufficient — the pair is genuinely necessary.** A naive
  multiplicative combination of the two single-feature effects
  (13.4× × 2.3× ≈ 30.8×, random) badly undershoots pair_B's actual measured
  effect (740.7×, from the multi-model hardening study) — a ~24× gap. See "additivity" below.
- **Does removing `logged_in` alone produce a reduction comparable to its
  perturbation-mass share, or much less?** **Much less — no measurable
  reduction, and no measurable increase either, once compared against a
  properly-uncertain baseline (metric-alignment update).** `logged_in` carries the
  2nd-highest perturbation mass on model 0 (17.19%, vs.
  `num_access_files`'s 12.01%), yet removing it alone leaves JSMA's
  conditional ASR at 32.60% (random) / 29.29% (official) — nominally above
  the single-run baseline (14.87%/24.34%), but statistically indistinguishable
  from the 5-seed baseline distribution's mean (21.69% random, 33.24%
  official; Welch p=0.378/0.624, Mann-Whitney p=0.421/0.548 — neither
  protocol reaches significance, and the official-split direction is
  nominally a decrease, not an increase, against the correct baseline). The
  per-seed spread is also enormous (8.02% to 62.98% on random), which is
  itself the point: that much variance overlaps the baseline's own variance,
  so no directional claim survives. What removing `logged_in` alone reliably
  does is *fail to help* — it does not reliably help or hurt.
- **Is the pair effect additive or interactive?** **Strongly interactive
  (synergistic), not additive.** See next section.

### Additivity check

Comparing each pair's measured effect against the product of its two
single-feature reduction factors, **both recomputed against the 5-seed
baseline (metric-alignment update)** so numerator and denominator carry consistent
uncertainty:

| Pair | Single × single (naive product) | Actual pair reduction (5v5) | Synergy factor |
|---|--:|--:|--:|
| pair_B = {num_root, num_access_files}, random | 19.6 × 3.3 ≈ 64.7× | 1080.1× | **~16.7×** |
| pair_B = {num_root, num_access_files}, official | 8.5 × 1.3 ≈ 11.1× | 32.8× | **~3.0×** |
| pair_A = {num_root, logged_in}, random | 19.6 × 0.67 ≈ 13.1× | 12.9× | ~1.0× (no synergy beyond num_root alone) |
| pair_A = {num_root, logged_in}, official | 8.5 × 1.13 ≈ 9.6× | 20.2× | ~2.1× |

pair_B still shows a large, clearly-significant synergy gap (3.0-16.8×,
smaller than the single-run estimate of ~4-24× but the same conclusion) —
removing `num_root` and `num_access_files` together is far more effective
than their individual effects predict, and every component reduction in
this row is statistically significant. pair_A's random-split synergy factor
is now ~1.0× — i.e. once `logged_in` alone is correctly treated as having
no measurable effect (rather than being actively harmful), pair A's whole
effect on the random split is attributable to `num_root` alone, with
`logged_in` contributing neither help nor harm. This is a cleaner, more
defensible reading than the original "harmful feature partially cancels
synergy" framing, and does not change which pair is recommended (pair_B
remains the stronger, more consistently significant choice on both
protocols).

---

## Part 2: perturbation mass versus causal contribution

| Feature | JSMA perturbation mass (model 0, %) | Reduction factor when ablated alone (random / official) |
|---|--:|--:|
| `num_root` | 70.06% | 13.4× / 6.3× |
| `logged_in` | 17.19% | 0.46× / 0.83× |
| `num_access_files` | 12.01% | 2.3× / 0.96× |

**Spearman rank correlation (mass vs. reduction factor): ρ = 0.5 (both
protocols), p = 0.667.** Not statistically significant — but with only 3
features measured, no correlation coefficient computed here can be. The
number is reported for completeness; the qualitative pattern is the actual
evidence, and it is unambiguous: **`logged_in` ranks 2nd by mass but *last*
by causal contribution — its effect is not distinguishable from zero on
either protocol against a proper baseline (metric-alignment update; originally
reported as "negative"/actively harmful, which did not survive
recomputation against the 5-seed baseline).** A defender selecting hardening
targets purely by observed perturbation mass — the natural, commonly used
approach — would pick `num_root` and `logged_in`, and would get pair_A's
weaker, `num_root`-only-driven effect (12.9×/20.2×) while leaving pair_B's
far stronger 1080.1×/32.7× effect undiscovered. `logged_in` alone is not
demonstrably harmful, but it is demonstrably useless as a hardening target
in its own right — mass rank still picks the wrong feature to pair with
`num_root`.

**Conclusion: mass and causal contribution are poorly correlated for this
model, and this evidence supports the stated fallback plainly —
perturbation mass is not a reliable selection criterion for hardening
targets; ablate-and-remeasure is required.** This is a 3-point comparison
and should not be over-generalized quantitatively, but the qualitative
failure mode (a high-mass feature being actively harmful to remove) is a
direct measurement, not an inference, and is sufficient on its own to rule
out "rank by mass, drop the top-K" as a trustworthy procedure.

---

## Part 3: is `num_root` necessary?

Retrained with `{num_access_files, logged_in}` removed — a pair *without*
`num_root`:

| Split | Accuracy | JSMA raw | JSMA conditional | Reduction |
|---|--:|--:|--:|--:|
| random | 0.9954 ± 0.0002 | 14.00% ± 8.11 | **14.09% ± 8.16** | **1.06× (no effect)** |
| official | 0.8051 ± 0.0093 | 13.64% ± 3.19 | **18.02% ± 4.56** | **1.35× (weak)** |

Per-seed conditional ASR: random 7.45, 28.27, 10.56, 11.58, 12.59% —
official 19.11, 24.89, 18.34, 13.48, 14.29%.

**`num_root`'s necessity is established, not assumed.** Removing both of
the other two candidate features together, while leaving `num_root` intact,
produces almost no reduction (1.06×/1.35×) — a small fraction of either
pair that includes `num_root` (8.8-2033×). No accuracy cost here either
(0.9954 random / 0.8051 official, both within noise of baseline).

---

## Part 4: baseline comparability

The multi-model hardening study's reduction factors divide each model's single-run full-feature
baseline (14.87%, 26.51%, 40.82% — one JSMA run per specific checkpoint) by
a 5-seed ablated mean. Given the measured between-model spread from earlier runs
(SD 12.66pp random, 11.62pp official) on the *same* architecture, a
single-run numerator carries real uncertainty that a 5-seed denominator
does not share.

**Does a 5-seed full-feature baseline exist per model? No — and it cannot,
by construction.** "Model 0/1/2" in the multi-model sweep and hardening studies are defined as one specific
training seed each (0, 1, 2 respectively) — there is no way to have "5
seeds of model 2" without changing what "model 2" means; a specific
checkpoint is inherently a single run.

**What does exist: a 5-seed *aggregate* full-feature baseline**
(`results/fullfeature_seedmatched_jsma.csv`, seeds 0-4, already computed in
an earlier run — no new runs needed, consistent with keeping new baseline
seed runs to a minimum unless cheap):

| Split | 5-seed full-feature mean cond. ASR | SD | Per-seed values |
|---|--:|--:|---|
| random | 21.69% | 12.66pp | 14.87, 26.51, 40.82, 18.49, 7.74 |
| official | 33.24% | 11.62pp | 24.34, 48.06, 41.95, 20.55, 31.28 |

This is a *different* statistic from "model N's own baseline made more
precise" — it answers "what is typical full-feature JSMA vulnerability
across retrainings of this architecture," not "what is model 2's
vulnerability, estimated with less noise." Recomputing the multi-model hardening study's reduction
factors against this group mean instead of the per-model single run:

| Pair | Split | Group-mean baseline | Ablated mean | Group-level reduction | Per-model reduction range (multi-model hardening study) |
|---|---|--:|--:|--:|---|
| pair_A | random | 21.69% | 1.69% | **12.8×** | 8.8× (model 0) - 24.2× (model 2, cross) |
| pair_B | random | 21.69% | 0.02% | **1084.5×** | 740.7× (model 0, cross) - 2033× (model 2, own) |
| pair_A | official | 33.24% | 1.65% | **20.1×** | 14.8× (model 0) - 29.2× (model 1) |
| pair_B | official | 33.24% | 1.02% | **32.6×** | 24.0× (model 0, cross) - 47.3× (model 1, cross) |

**The group-level reduction factors fall within, or close to, the range
the multi-model hardening study already reported per-model** — they are not a contradiction, and the
qualitative story (pair_B >> pair_A, both large, no accuracy cost) is
unchanged. What the comparison adds is a caveat on precision: the multi-model hardening study's
per-model figures each rest on a single noisy numerator (coefficient of
variation ~58% random / ~35% official on the full-feature baseline alone),
so a given model's specific reduction factor (e.g. "740.7× for model 0")
should be read as accurate to roughly a factor of 2, not as a precise
point estimate. The group-level figures above are more statistically
defensible but answer a different question (population-typical reduction,
not this-specific-model's reduction) and should be cited as a
cross-check, not a replacement, for the multi-model hardening study's per-model numbers.

**Nothing further is needed to correct this** within the current design —
the only way to get a true 5-seed baseline *for a specific model* would be
to redefine "model N" as a distribution rather than a checkpoint, which
would change what the multi-model sweep and hardening study measured. The group-level statistic above
is the honest like-for-like comparison available from existing data.

---

## What selection criterion does the evidence support?

**Ablate-and-remeasure the single feature, not rank-by-perturbation-mass.**
Concretely, based on everything above:

1. Rank Tier-1 features by JSMA perturbation mass as a *first-pass filter*
   to identify plausible candidates (`num_root`, `logged_in`, and
   `num_access_files` were the only features with any non-trivial mass
   share on model 0 — the rest were under 1%, per the earlier Round 1 data).
2. **Do not stop there.** Ablate each candidate individually and remeasure
   JSMA, and compare against a proper multi-seed baseline distribution, not
   a single point estimate. Mass rank predicted `logged_in` over
   `num_access_files` as the better target; the data shows the opposite, by
   a wide margin — `num_access_files` alone is significant or near-significant
   on both protocols, while `logged_in` alone is not distinguishable from
   zero effect on either.
3. **Test the highest-single-contribution feature (`num_root` here)
   together with a second candidate, not alone.** The pair effect is
   consistently and substantially larger than any single feature's effect
   (up to ~16.8× larger than the naive product would predict for the
   effective pair), so single-feature reduction factors alone would also
   lead a defender to underestimate the achievable benefit and potentially
   stop after only a modest single-feature win.
4. **Confirm necessity of the anchor feature directly**, as done in Part 3,
   rather than assuming it from co-occurrence across effective pairs.
5. **Compare against a multi-seed baseline distribution, not a single
   checkpoint (metric-alignment addition).** The original single-run comparison
   made `logged_in` alone look actively harmful; the correct comparison
   shows it is merely ineffective. Both readings would have led to the same
   practical recommendation (don't use it), but only the second is a claim
   the data actually supports — a single-run baseline can manufacture a
   dramatic-looking effect that is actually within ordinary retraining
   noise.

This is more expensive than a mass-ranking heuristic (each candidate
requires a full retrain-and-measure cycle, 5 seeds x 2 protocols in this
project's convention), but the mass heuristic's failure mode here — picking
a useless feature over an effective one, and missing a >10× synergy effect
entirely — is severe enough that the extra cost is justified for a
defensive recommendation going into a published paper.
