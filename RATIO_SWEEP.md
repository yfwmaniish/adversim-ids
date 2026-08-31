# Mutable-ratio sweep

> NSL-KDD, random split, MLP. 7 mask sizes × 4 selection arms × 5 seeds × 4
> classical attacks = 560 cells, 560/560 completed, 0 failures (420 from the
> original 3-arm sweep, 140 from the nested arm added after review).
> Source: `results/ratio_sweep.csv` (combined, all 4 arms) /
> `results/ratio_sweep_{random,best,worst,nested_clean}.csv` (per-arm shards)
> / `results/ratio_sweep_agg.csv` (mean/SD aggregate). Figure:
> `results/figures/ratio_sweep.png` (now 4 panels). Tier definitions and
> per-feature justifications: `adversim/constraints/tiers.py`.
>
> **Update: the nested arm overturns the original headline.** The
> random arm's JSMA peak-then-collapse, reported below as this sweep's
> single most attack-sensitive result, does not survive a design that
> isolates subset size from subset composition. Under nesting — where a
> larger mask can only add features, never lose the ones a smaller mask
> already had — **JSMA rises monotonically like every other attack in this
> sweep, reaching 28.82% at size 48, not falling to ~6%.** The random arm's
> "collapse" was the probability that a fresh random draw at large sizes
> excludes `num_root`/`num_access_files`, not a property of mutable-set size
> itself. See "The nested arm" section below for the full comparison; the
> "Headline result" and "Why: JSMA is sensitive to..." sections immediately
> following this note are preserved as originally written; where their
> claims don't survive the nested arm, that's added there and here, not by
> editing the original text.

> **Update (Part 2) — what "5 seeds" varies in this document.**
> Every table below (unless stated otherwise) uses a **single fixed target
> checkpoint** (`models/saved/mlp_nslkdd.pt`, loaded once at the top of
> `scripts/run_ratio_sweep.py` and never retrained) for the entire 560-cell
> sweep. "Seed" here means the **subset-draw seed** (which features the
> random/nested arm selects at a given size -- best-first/worst-first use a
> fixed ranking, so their FGSM/PGD/JSMA rows are bit-identical across the 5
> "seeds" by construction, as already disclosed above) **combined with the
> attack's own randomness** for NES specifically (the same seed value drives
> both, via `set_all_seeds(seed)` called twice in the sweep loop). **No cell
> in this document captures target-model retraining variance.** An earlier
> check (Issue 2) measured that source directly by retraining the same full-feature
> MLP 5 times: JSMA conditional ASR on this exact (NSL-KDD random, MLP) combo
> ranged 7.7%-40.8% (SD 12.66pp) -- comparable in magnitude to this sweep's
> entire dose-response range (1.82%-28.82% for JSMA under nesting). Whether
> the nested arm's monotonicity survives across independently trained target
> models is tested directly in "The nested arm" section below via a
> dedicated multi-model rerun (Part 1;
> `results/MULTI_MODEL_SWEEP.md`).

> **Update (Part 3) — the feature-hardening section below is single-model; the
> paper's version is replicated across three.** The "Feature hardening" section
> at the end of this document reports one architecture (MLP) on one dataset
> (NSL-KDD), with 5 seeds on both the full-feature baseline and the ablated
> configuration, and closes by flagging replication as unchecked. That
> replication has since been done. Removing `num_root`/`num_access_files`
> reduces JSMA conditional ASR by **740×, 1320× and 2033×** on the random split
> across three independently trained target models, and by **24.0×, 47.3× and
> 41.3×** on KDDTest+, with accuracy, precision, recall, F1 and FPR unchanged
> within noise on every condition and both protocols (largest deviation in any
> metric: 0.002). The ~740× / ~24×
> figures below correspond to the first of those three models. See
> `results/HARDENING_MULTIMODEL.md` and Section VI of the paper. As elsewhere
> in this document, the original text is preserved rather than edited; this
> note supersedes it.

## Why this experiment exists

The claim that mutable-feature ratio drives adversarial vulnerability, made
by comparing NSL-KDD (13.1% mutable) against CICIDS2017 (26.8–28.2%
mutable), is confounded — those two datasets differ in era, feature
semantics, class balance and feature count as well as in ratio. This sweep
holds dataset, model, samples and attack hyperparameters fixed and varies
only which and how many features are mutable, within NSL-KDD alone.

## Design recap

- Sizes: 4, 8, 12, 16, 24, 32, 48 (ratios 3.3%, 6.6%, 9.8%, 13.1%, 19.7%,
  26.2%, 39.3% of 122 total features)
- Tier gating: size ≤16 draws from Tier 1 only (the existing, unmodified
  16-feature mutable set); 16<size≤28 draws from Tier 1∪2 (28 features,
  12 new ones with individually written justifications); size>28 draws from
  Tier 1∪2∪3 (all 122 — Tier 3 is the remainder, matched by prefix:
  `dst_host_*`, `protocol_type_*`, `service_*`, `flag_*`)
- Arms: **random** (uniform sample from the size-appropriate pool, redrawn
  per seed — the primary result), **best-first** (top-K by a saliency
  ranking computed once on the clean model and held fixed across all sizes
  — upper bound), **worst-first** (bottom-K by the same fixed ranking —
  lower bound)
- A structural consistency check confirms the mechanism is correct rather
  than assumed: **at size 16, all three arms are byte-identical** (16 is
  exactly the size of the Tier-1-only pool, so every arm's "different
  selection rule" reduces to the same single set). Every table below shows
  this.

## Headline result: the random arm does *not* rise uniformly — it depends entirely on the attack

> **This section describes the random arm only, and its JSMA finding is
> superseded — not merely qualified — by "The nested arm" section further
> down.** Preserved here unedited because the random-arm result is real and
> the divergence from the nested arm is itself the point; do not read the
> JSMA row below as this document's conclusion about JSMA. Skip to "The
> nested arm" for the corrected picture.

| attack | Spearman ρ (size vs mean ASR) | monotonic non-decreasing? | curve (ASR%, sizes 4→48) |
|---|--:|---|---|
| FGSM | +1.000 | **yes** | 2.2, 3.3, 4.1, 5.2, 5.5, 6.0, 9.7 |
| PGD | +0.964 | no (tiny dip at 24) | 1.9, 3.1, 3.8, 4.7, 4.4, 5.2, 7.1 |
| NES | +0.631 | no (plateaus from 16) | 4.6, 5.5, 6.1, 6.7, 6.7, 6.1, 6.5 |
| **JSMA** | **+0.429** | **no — peaks then collapses** | **1.8, 4.5, 6.8, 14.8, 7.9, 6.1, 6.1** |

**FGSM rises cleanly and monotonically across the full range — the textbook
"more open features, more vulnerable" story, and the only attack of the
four where it holds without qualification.** PGD is monotonic to within
noise (one dip of 0.3pp at size 24 against a 5-seed SD comparable to that
gap). NES rises through size 16 and then **plateaus** — additional mutable
features past the existing mask buy it essentially nothing (6.1–6.7% across
sizes 16–48, a 0.6pp band).

**JSMA is the one attack that actively reverses.** It peaks *exactly* at
size 16 — the existing, unmodified Tier-1 mutable set — at 14.8%, then
**collapses to roughly 6% and stays there through size 48**, a peak-to-floor
drop of nearly 9 percentage points, or a >2× relative decline, that never
recovers. This is not noise: the rise from 4→16 and the fall from 16→48 are
both smooth and monotonic in their own right (rho within each half-segment
is close to ±1); it is a genuine single-peaked curve, not scatter around a
flat line.

## Why: JSMA is sensitive to *which* features are open, not *how many*

The best-first/worst-first arms bound the answer directly:

| attack | best-first (upper bound), size 4→48 | worst-first (lower bound), size 4→48 | spread at size 48 |
|---|---|---|--:|
| FGSM | 1.9, 4.3, 4.8, 5.2, 6.3, 7.3, 9.0 | 1.1, 2.2, 5.2, 5.2, 6.2, 5.8, 9.7 | 9.0% vs 9.7% — **1.08×** |
| PGD | 1.9, 4.3, 4.4, 4.7, 5.4, 5.5, 6.4 | 0.4, 1.0, 4.4, 4.7, 5.8, 5.4, 6.5 | 6.4% vs 6.5% — **1.02×** |
| NES | 2.4, 6.1, 6.6, 6.7, 6.9, 7.1, 7.2 | 4.2, 5.2, 6.2, 6.7, 6.6, 5.6, 5.9 | 7.2% vs 5.9% — **1.22×** |
| **JSMA** | 0.0, 14.6, 14.8, 14.8, 15.4, **89.5**, **90.8** | 0.5, 0.5, 15.1, 14.8, 15.6, **0.5**, **0.7** | **90.8% vs 0.7% — 130×** |

At size 48, FGSM/PGD/NES vary by at most 22% relative to each other
depending on which specific features are open — they are dominated by how
many features they have to spread perturbation across, largely indifferent
to which ones. **JSMA varies by 130× across the same two arms at the same
size.** Given the *right* features (best-first), JSMA reaches 90.8% — higher
than any other classical attack anywhere in this sweep. Given the *wrong*
features (worst-first) at the same size, it is almost inert at 0.7%.

The mechanism this points to: JSMA is a sparse, saliency-greedy attack — it
picks a small number of features to perturb heavily, guided by the
model's own gradient signal at each step. Confined to Tier 1 (or Tier
1∪2), its greedy search is already operating over a small, curated,
high-value set (this is exactly why the original finding was that JSMA
concentrates on `num_root`/`num_access_files`). Once Tier 3 opens
up (size >28), two very different things can happen depending on what
"opening up" means for that arm:

- **best-first**: the fixed saliency ranking's top slots beyond 28 turn out
  to include Tier-3 features (per-feature saliency was computed once, model-
  wide, and Tier 3 was never excluded from that ranking) that are
  *individually* more attack-useful than anything left in Tier 1∪2. JSMA,
  handed exactly those, exploits them ferociously (89.5%→90.8%).
- **random / worst-first**: the newly available Tier-3 features are
  diluting noise, not signal — mostly low-saliency `service_*`/`flag_*`
  one-hot columns and `dst_host_*` window statistics that a greedy
  saliency search wastes perturbation budget probing before it can
  concentrate on what actually works. ASR falls correspondingly.

FGSM/PGD/NES don't show this because they don't concentrate: FGSM/PGD move
every mutable feature a small fixed or gradient-signed amount simultaneously,
and NES estimates a dense gradient over the whole mutable set — adding more
features to a dense, distributed perturbation dilutes its per-feature
budget only gradually, not catastrophically, regardless of whether those
features happen to be useful.

**The paragraphs above describe the random arm. A subsequent review correctly
identified that the random arm cannot distinguish "JSMA collapses because
there are more features to dilute across" from "JSMA collapses because a
random draw at large sizes has a falling probability of including
`num_root`/`num_access_files`, the two features it depends on."** At size
48, a Tier-1 feature's probability of appearing in a random draw is
**48/122 ≈ 39.3%** — the size-gated pool used by the random arm at size 48
is genuinely all 122 features once Tier 3 opens (`eligible_pool()` in
`scripts/run_ratio_sweep.py`), and a uniform draw of 48 from that pool of
122 gives each specific feature a 48/122 marginal inclusion probability by
direct hypergeometric calculation. **Correction (verified during a
docx cross-check):** an earlier version of
this paragraph stated "~4.2/16 ≈ 26%" and called the 48/122 figure the
"naive" one to be corrected away from — that was backwards. 39.3% is the
correct value, confirmed both analytically (16 × 48/122 = 6.295 Tier-1
features retained in expectation, i.e. 6.295/16 = 39.3%) and empirically,
directly from the five recorded random-arm seeds at size 48
(`results/ratio_sweep_random.csv`): Tier-1 retention counts were 7, 2, 7,
7, 8 out of 16, mean 6.2/16 ≈ 38.75% — matching the analytical figure, not
the erroneous 26%. The nested arm below settles which explanation for
JSMA's collapse is correct.

## The nested arm: the random-arm collapse is composition, not ratio

**Construction** (`nested_ordering()` / `nested_subset()` in
`scripts/run_ratio_sweep.py`): one random ordering per seed over all 122
features, built by shuffling Tier 1, then Tier 2, then Tier 3 independently
(same seed) and concatenating shuffled-Tier1 + shuffled-Tier2 +
shuffled-Tier3. Each mask size takes the first `size` features of that
seed's ordering. Verified directly before the run: nesting holds for every
seed tested (`subset(4) ⊂ subset(8) ⊂ ... ⊂ subset(48)`), size 16 equals
Tier 1 exactly, and tier composition matches the design
(size 24: 16 Tier1 + 8 Tier2; size 32: 16+12+4; size 48: 16+12+20). A
larger nested mask can only add capability, never remove a feature a
smaller mask already had — so `num_root`/`num_access_files`, present in
every nested subset from size 16 up, are present at size 48 too. 140 cells
(7 sizes × 5 seeds × 4 attacks), 140/140 completed, 0 failures. **Single
fixed target checkpoint throughout (§ note at document top) -- seed here is
the subset-draw seed, not a target-model seed.**

**Addition — answered: yes, monotonicity survives across independently
trained target models.** The absolute ASR range this table spans
(1.82%-28.82% for JSMA) is comparable in magnitude to the 7.7%-40.8%
between-model spread measured earlier on the same (NSL-KDD random, MLP,
JSMA) combination, so the question was live, not academic. Reran the nested
arm alone across 3 independently retrained target models (420 cells,
0 failures): **all 12 (attack x model) combinations are monotonic
non-decreasing, Spearman rho = +1.000 in 11 of 12 cases and +0.991 in the
twelfth (an exact tie, not a decrease)** — the stronger of the two possible
outcomes. The *existence* of the monotonic relationship is robust to which
model gets trained. Its *magnitude* is not, for JSMA specifically: at size
16 (no subset randomness left, so 100% of the spread is target-model
variance), conditional ASR is 14.87% / 26.51% / 40.82% across the 3 models —
a ~2.7x range from training seed alone, on the identical feature subset.
FGSM/PGD/NES's between-model spread is comparatively small at every size.
Full tables, the between-model-vs-within-model variance comparison, and a
banded version of this section's figure are in `results/MULTI_MODEL_SWEEP.md`.

### Every attack is monotonic under nesting — including JSMA (single model)

**Metric note (added during a verification pass):** this table reports
**raw ASR**, matching the original table this document was built
from. `results/figures/multi_model_nested_sweep.png` and
`results/MULTI_MODEL_SWEEP.md` plot **conditional** ASR for the same
cells instead — the two are close but not identical on this single-protocol,
near-zero-floor data (e.g. JSMA/size 48/model 0: 28.82% raw vs. 28.96%
conditional), because raw and conditional ASR only diverge when the
`no_attack` floor is non-trivial, and NSL-KDD's random-split floor is
~0.5%. A reader cross-referencing this table against Fig 2 should expect
numbers that agree to within ~0.1-0.2pp, not exactly — they are two
different metrics computed on the same underlying cells, not the same
metric measured twice.

| attack | Spearman ρ | monotonic non-decreasing? | mean raw ASR%, sizes 4→48 |
|---|--:|---|---|
| FGSM | +1.000 | yes | 2.24, 3.32, 4.06, 5.20, 6.02, 7.02, **13.72** |
| PGD | +1.000 | yes | 1.92, 3.10, 3.84, 4.70, 5.24, 5.84, 8.04 |
| NES | +1.000 | yes | 4.64, 5.50, 6.08, 6.74, 6.88, 6.94, 7.14 |
| **JSMA** | **+1.000** | **yes** | 1.82, 4.54, 6.84, 14.80, 15.28, **19.54**, **28.82** |

Every attack in the nested arm has a perfect rank correlation with size —
zero exceptions, zero dips. JSMA is not an outlier under nesting; it is the
attack whose ASR grows *fastest* in relative terms once Tier 3 opens
(15.28%→28.82% from size 24 to 48, versus FGSM's 6.02%→13.72% and NES's
essentially flat 6.88%→7.14%).

### Nested vs random, JSMA, every size

| size | random-arm JSMA | nested-arm JSMA | nested / random |
|--:|--:|--:|--:|
| 4 | 1.82% | 1.82% | 1.00× (identical pool, near-identical draw) |
| 8 | 4.54% | 4.54% | 1.00× |
| 12 | 6.84% | 6.84% | 1.00× |
| 16 | 14.80% | 14.80% | 1.00× (both arms are exactly Tier 1 here, by construction) |
| 24 | 7.88% | **15.28%** | **1.94×** |
| 32 | 6.06% | **19.54%** | **3.22×** |
| 48 | 6.08% | **28.82%** | **4.74×** |

Sizes 4–16 match almost exactly between the two arms (both draw from the
same 16-feature Tier-1 pool, and for these sample sizes a random draw and a
shuffled-prefix draw of the same pool overlap heavily). **The two arms
diverge sharply and monotonically from size 24 onward, in exactly the size
range where the random arm starts being able to lose Tier-1 features and
the nested arm structurally cannot.** By size 48 the nested arm's JSMA is
4.74× the random arm's.

### Verdict

**JSMA is flat or rising under nesting.** The random-arm collapse was
composition, not ratio: subset size alone does not suppress JSMA once
feature *loss* is taken off the table. The correct restatement of this
sweep's finding about JSMA is not "constraining mutable-feature count
suppresses JSMA past a threshold" — it is **"JSMA's effectiveness depends
almost entirely on whether it retains access to `num_root` and
`num_access_files`; every other feature, in any quantity, is close to
irrelevant to it."** That restatement is also consistent with the
best-first/worst-first bound reported earlier (130× spread at size 48
depending on which features are available) — best-first and nested agree
with each other (both show JSMA rising once high-value features are
reachable) and both disagree with random and worst-first (which can lose or
never gain those specific features). The four-arm picture is coherent: **it
was never about how many features are open. It was always about whether
`num_root`/`num_access_files` are among them.** This also directly connects
to the optional feature-drop retrain below — if those two features are what
JSMA's entire size-dependence reduces to, removing them from the model is
the correct-scoped intervention, not shrinking the mutable-feature count.

## Best-first above size 28 is an unconstrained bound, not a realisable attack

**Caveat, confirmed directly from the data, not just in principle:** saliency
for best-first was computed model-wide, over all 122 features, with Tier 3
included in the ranking from the start. Above the tier boundary (size >28),
best-first is a pure global-saliency top-K — it is *not* "all of Tier 1∪2,
then fill with the best of Tier 3." Tier composition of the actual selected
subsets:

| size | Tier 1 selected | Tier 2 selected | Tier 3 selected |
|--:|--:|--:|--:|
| 32 | 8 of 16 | 3 of 12 | 21 of 94 |
| 48 | 8 of 16 | 3 of 12 | 37 of 94 |

**At size 32, best-first excludes half of Tier 1** in favour of Tier-3
features with higher raw saliency. The size-48 subset's Tier-3 members are
almost entirely `service_*` one-hot levels (`service_IRC`, `service_gopher`,
`service_imap4`, `service_nntp`, `service_uucp`, `service_finger`,
`service_ssh`, `service_login`, `service_whois`, `service_systat`, ... — 37
of the 48 selected features are `service_*`/`flag_*`/`dst_host_*`, see the
full list in `results/ratio_sweep_best.csv`). This is a stronger problem
than "attacker with more access than the threat model grants": perturbing
individual `service_*` one-hot columns independently, without preserving
"exactly one service is active," produces a flow that cannot correspond to
any real connection — it is not merely unconstrained, it is
**structurally invalid input**, off the training-data manifold in a way the
model was never conditioned on. `adversim/constraints/tiers.py` already
documents this exact reasoning as the justification for placing
`service_*`/`protocol_type_*`/`flag_*` in Tier 3 to begin with; the size-32/48
best-first figures are the concrete demonstration of why.

**Comparison against the mask-off ablation.** Stage C2's reseeded ablation
(`results/ablation_mask_v2_nslkdd.csv`) gives JSMA 96.3% with every one of
the 122 features unconstrained. Best-first reaches 89.5% (size 32) and 90.8%
(size 48) — using only 32 or 48 of those 122 features, chosen for saliency.
**These are consistent, not contradictory**: best-first at size 48 is
already within 5.5pp of the fully-unconstrained figure using under 40% of
the feature space, which is exactly what "pick the highest-saliency features
first" should produce — most of the ablation's gain comes from a
minority of features, and best-first finds that minority directly. The
remaining gap to 96.3% is the marginal value of the other ~74 lower-saliency
features the size-48 subset excludes.

**Every best-first figure above size 28 in this document (32, 48) should be
read as an unconstrained upper bound on what a saliency-directed search
could achieve if the attacker controlled arbitrary features, including
structurally invalid one-hot perturbations — not as a result attributable
to any realisable attacker under this project's threat model.** Sizes 4
through 24 do not have this problem: at those sizes the tier-gated pool
itself excludes Tier 3, so best-first's selection is confined to Tier 1∪2
regardless of what the global ranking would prefer.

## Crossover

JSMA and PGD swap relative ranking twice in the random arm:

- **Near size 4**: JSMA (1.8%) is very slightly *below* PGD (1.9%) — close
  to a tie, within seed noise, not treated as a meaningful crossover on its
  own.
- **Between size 32 and size 48**: JSMA (6.1%, 6.1%) falls *below* PGD
  (5.2%, 7.1%) — PGD overtakes JSMA and stays ahead through the top of the
  sweep. This is the crossover that matters: **for any mask size above ~32
  features on NSL-KDD, PGD is a more effective attack than JSMA in the
  random arm**, the reverse of the relationship at every size from 8
  through 24, where JSMA leads PGD by 1.5× to 3.1×.

FGSM and PGD never cross in the random arm — FGSM ≥ PGD at every one of the
7 sizes, by 0.3–2.6pp. PGD is consistently the weaker of the two gradient
attacks across this entire sweep, unlike NES and JSMA, whose ranking
relative to the gradient attacks does move (see Crossover above).

## Smooth vs threshold

- **FGSM, PGD**: smooth in every arm — no sudden jumps, consistent with a
  perturbation strategy (fixed-eps, roughly uniform across mutable
  features) that scales gradually with how much room it has.
- **NES**: smooth rise then a smooth plateau — no threshold.
- **JSMA**: **explicitly threshold-shaped, and the threshold is the tier
  boundary itself.** In worst-first, sizes 12/16/24 sit in a tight 0.8pp
  band (15.1, 14.8, 15.6 — size 8, at 0.5%, is not part of this band; the
  flatness is specific to the Tier-1∪2 region once it's large enough to
  contain the historically JSMA-favoured features) and then the curve
  **drops sharply** the moment Tier 3 opens at size 32 (15.6%→0.5%). In the
  best-first arm the same size-24-to-32 boundary produces a sharp *rise*
  instead (15.4%→89.5%, +74pp in one step). In the random arm the tier
  boundary produces neither a plateau nor a cliff but the location of the
  overall peak-then-decline is the same size-16-to-24 region where Tier 2
  starts admitting non-Tier-1 features at all. In every arm, something
  distinctive happens right at the tier boundaries — this is not a property
  of mask size in the abstract, it is a property of exactly where the
  tier-gating rule sits, which is itself a defensibility judgement call
  (`adversim/constraints/tiers.py`), not a natural constant. A different
  Tier 2/3 boundary would move these thresholds.

## Where NSL-KDD and CICIDS2017 fall on the curve

Mapping CICIDS2017's mutable ratios onto NSL-KDD's 122-feature size scale
(ratio × 122): NSL-KDD's own 13.1% is size 16 exactly (by construction —
it's the reference point). CICIDS2017 original's 28.2% maps to **size
≈34.4**; corrected's 26.8% maps to **size ≈32.7** — both fall just past the
Tier 2→3 boundary (size 28), in the same size range (32–48) where the
random arm shows FGSM/PGD/NES still gently rising but **JSMA has already
collapsed to its post-peak floor (~6%)**.

This reframes an open question: why does RF
collapse against CICIDS2017's *NES* specifically rather than something
saliency-based, and why did the ablation (§C2 finding) show
CICIDS2017's mask barely gates FGSM/PGD/NES but strongly gates JSMA? The
ratio sweep's random-arm curve is consistent with both: at a mutable-ratio
position equivalent to CICIDS2017's, JSMA is exactly past its peak and back
down near the gradient attacks' level (~6% vs FGSM 6.0–9.7%, PGD 4.4–7.1%)
— it has lost its earlier size-16-region advantage over the distributed
attacks, matching the CICIDS2017 ablation's own finding that JSMA is no
longer disproportionately effective relative to FGSM/PGD there (§C2). The
ratio sweep does not, by itself, explain RF's specific vulnerability to
NES on CICIDS2017 (this sweep is MLP-only) — that remains an open question,
not resolved here.

## What this means for the paper's central causal claim

**Correction from an earlier draft of this document:** that draft described
size 16 as sitting at "the worst point on the curve," implying the deployed
mask is poorly chosen and a smaller one would have been safer against JSMA.
That framing was wrong about what sizes 4, 8 and 12 represent. They are
**not** a defensive configuration available to whoever deploys this IDS —
they describe an *attacker* with less access than this project's own threat
model grants, which is not a lever anyone operating the system can pull. The
mutable mask is a property of which features are physically/protocol-level
attacker-controllable (§ `adversim/constraints/tiers.py`), not a dial the
defender turns down for safety; an attacker who can already reach
`num_root`/`num_access_files` doesn't lose that reach because a researcher
draws a smaller Tier 1 for a sweep.

**The defender's actual lever is different: which features the *model*
consumes at all.** Dropping `num_root`/`num_access_files` from the model's
input space entirely (not from the attacker's *reach* — from what the
classifier looks at) would remove JSMA's two highest-value targets and,
based on this sweep, plausibly reduce its peak ASR — but every feature the
model stops looking at is also a feature it can no longer use to detect
genuine attacks, and `num_root`/`num_access_files` are exactly the pair the
original feature-attribution analysis flagged as carrying real detection
signal. Whether that trade is worth making is an empirical
question about accuracy cost, not something this sweep measures — the
sweep varies attacker access, not model input features, and those are
different interventions. See the optional feature-drop retrain below for a
direct measurement of that specific trade-off.

**What the sweep supports, now that the nested arm has resolved the
question:** "constraining the mutable feature ratio suppresses attack
success" is true for FGSM, PGD and NES **and, once composition is
controlled for, true for JSMA too** — every attack in the nested arm rises
monotonically with size (Spearman ρ = +1.000, all four). The random arm's
JSMA peak at size 16 was **not** a ratio effect; it was the random arm
losing access to `num_root`/`num_access_files` as size grew past 16, at a
rate the nested arm structurally cannot replicate. There is no attack in
this sweep, on the arm that actually isolates count from composition, for
which "more mutable features" ever *reduces* ASR. The single most
attack-sensitive result in this investigation is therefore not "JSMA
reverses past a threshold" — it is **"the composition confound in an
unnested sweep is large enough to manufacture an apparent reversal where
none exists,"** which is a finding about sweep methodology as much as about
JSMA. See "The nested arm" section above for the full evidence.

This is reported as found. No mask size, tier boundary, or attack
hyperparameter was adjusted to produce a cleaner or more favorable curve —
including here, where the honest result is that this document's own
original headline finding does not survive a better-controlled version of
the same experiment.

## Feature hardening: dropping `num_root`/`num_access_files` — the decisive experiment

No longer optional: this section now reports both pending measurements from
the paper-restructuring plan's Section VI — accuracy cost on **both**
protocols with full per-class metrics, and **JSMA's actual ASR against the
ablated model** (not just the accuracy side of the trade). Source:
`scripts/measure_feature_hardening.py`, `results/feature_hardening_accuracy.csv`,
`results/feature_hardening_jsma.csv`. **Seed source: target-model training
seed** (unlike every table above this section) — each of the 5 seeds is a
full from-scratch MLP retrain, not a subset draw or attack-randomness seed;
these SDs do capture the between-model variance that §"seed source" at the
top of this document notes the sweep tables above lack. Checkpoints saved to
`models/saved/mlp_nslkdd_{split}_ablated_seed{n}.pt`. 5 seeds, both NSL-KDD
protocols, MLP retrained with `num_root`/`num_access_files` removed from the
model's input entirely; JSMA run against each ablated checkpoint with the
reduced 14-feature mutable mask (the existing 16-feature Tier-1 mask minus
the two dropped features — not a redefinition, those two entries simply no
longer correspond to any model input) on the identical attack-sample flows
the full-feature baseline used.

### Accuracy cost — still not measurable, on either protocol

| protocol | | accuracy | attack precision | attack recall | attack F1 | FPR | normal precision | normal recall |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| random | full-feature baseline | 0.9955 ±0.0001 | 0.9956 ±0.0005 | 0.9947 ±0.0007 | 0.9952 ±0.0002 | 0.0038 ±0.0004 | — | — |
| random | ablated | 0.9952 ±0.0002 | 0.9949 ±0.0008 | 0.9949 ±0.0007 | 0.9949 ±0.0002 | 0.0045 ±0.0007 | 0.9956 ±0.0006 | 0.9955 ±0.0007 |
| official | full-feature baseline | 0.8080 ±0.0044 | 0.9659 ±0.0029 | 0.6870 ±0.0092 | 0.8029 ±0.0057 | 0.0320 ±0.0032 | — | — |
| official | ablated | 0.8096 ±0.0068 | 0.9679 ±0.0028 | 0.6883 ±0.0135 | 0.8044 ±0.0087 | 0.0302 ±0.0032 | 0.7020 ±0.0086 | 0.9698 ±0.0032 |

Every delta on both protocols is within 1 SD, several are within noise of
zero, and where there is a directional signal it favours the ablated model
(official-split accuracy +0.16pp, recall +0.13pp, FPR -0.18pp — all still
inside 1 SD, but consistently the "better" direction, not the "worse" one).
**This is not a random-split-only artefact — the null accuracy cost holds
on the harder, standard protocol too.**

### JSMA against the ablated model — the result the plan called decisive

| protocol | baseline (full-feature) JSMA | ablated-model JSMA | reduction |
|---|--:|--:|--:|
| random | raw 14.80%, cond 14.87% | raw **0.02% ±0.05**, cond **0.02% ±0.05** | **~740× raw, ~740× cond** |
| official | raw 19.70%, cond 24.34% | raw **2.80% ±1.41**, cond **1.02% ±1.38** | **~7× raw, ~24× cond** |

Per-seed values, random: raw = 0.0, 0.0, 0.1, 0.0, 0.0% — JSMA is not
merely reduced on the random split, it is functionally eliminated; 4 of 5
seeds show exactly 0% ASR out of 1000 attack samples. Official split shows
a real but much smaller residual (raw 1.1–4.5%, conditional 0.14–3.36%
across seeds) — JSMA against the harder, KDDTest+-trained ablated model
still finds *some* purchase, but at roughly 1/7 to 1/24 of its full-feature
effectiveness.

**This is the decisive result the paper-restructuring plan's Section VI
needed.** Removing two features that cost nothing to remove reduces JSMA's
effectiveness by more than an order of magnitude on the standard protocol
and by nearly three orders of magnitude on the random split. Combined with
the nested-arm finding above (JSMA's entire size-sensitivity reduces to
whether it retains these two features), the mechanism and the fix are now
both measured, not inferred: JSMA is dangerous because of `num_root`/
`num_access_files` specifically, and removing them is close to free.

**What this does not show:** whether JSMA migrates to the next-most-salient
feature pair once these two are gone (the residual 1–4.5% ASR on the
official split could be exactly that, or could be noise at N=1000 — this
run did not re-run saliency analysis on the ablated model to check which
features the residual attacks concentrate on). That is the natural
follow-up and is flagged as unresolved rather than assumed either way. This
result is also a single architecture (MLP) on one dataset (NSL-KDD) — not
checked against RF or CICIDS2017.

**Superseded in part (see Update Part 3 at top):** the single-architecture
caveat originally stated here no longer holds for target-model variation —
the result now replicates across three independently trained MLPs. It remains
unchecked against RF and against CICIDS2017.
