# Round 3 analysis plan, fixed before any number is seen

Written and committed before any round-3 measurement is run. Its purpose is to
fix the comparison families, the decision rules and the reporting rules in
advance, so that Holm-Bonferroni is applied to a family stated before data and
so that a null or partial result cannot be rescued by re-tuning afterwards.

Round 3 tests whether the paper's two main claims hold on a second dataset
(CICIDS2017, corrected release) and a second architecture (Random Forest).

- **Claim A (Section V).** Under nested feature orderings, vulnerability rises
  monotonically with the controllable ratio, and dense attacks scale with how
  many features are controllable while sparse attacks scale with which.
- **Claim B (Section VI).** Removing the few features a sparse attack depends
  on suppresses it by a large factor at negligible cost to detection.

**The outcome is not decided.** A null or partial result is acceptable and will
be reported as found.

## What this round does not do

It does not redo any of round 2 (`results/review2/`): the statistics, held-out
selection split, transport-feature null, per-family recall, realisability
projection and matched-budget attacks all stand. It does not re-run NSL-KDD MLP
hardening, which the paper and round 2 already cover. It does not reclassify any
feature taxonomy.

## Settings matrix

Five settings. The first is the paper's own and is quoted, not re-measured.

| Setting | Dataset | Target | Claim A | Claim B |
|---|---|---|:-:|:-:|
| S0 | NSL-KDD random | MLP | from the paper | from the paper and round 2 |
| S1 | CICIDS2017 corrected | MLP | C2 | C3 |
| S2 | NSL-KDD random | Random Forest | C4 | C4 |
| S3 | CICIDS2017 corrected | Random Forest | C4 | C4 |

## Attack density, taken from the paper and then measured

The dense / sparse split is the paper's own, from `results/paper_tables.md`:

- **Dense:** FGSM, PGD, NES, RL/PPO
- **Sparse:** JSMA, ZOO, RL/DQN

So in this round the dense attacks are FGSM, PGD and NES, and the sparse attacks
are JSMA and ZOO.

The paper itself records that this nominal label was **wrong for PPO on
NSL-KDD**, and settled the question by measuring the concentration of
perturbation mass (normalised entropy and Gini) rather than trusting the label
(`results/TRANSFERABILITY.md`). This plan therefore pre-commits to measuring
normalised entropy and Gini of each attack's Tier-1 perturbation mass on
CICIDS2017 and reporting it next to the dense / sparse label. If an attack's
measured concentration on CICIDS2017 contradicts its nominal label, the measured
value governs the reading and the discrepancy is reported explicitly. This is a
pre-registered use of the paper's own adjudication method, not a post-hoc
reclassification.

## Fixed attack and model parameters

These are frozen now. **If a claim does not replicate, none of them will be
changed afterwards**, and no mask size or threshold will be adjusted after the
fact. They are the committed defaults used throughout the repository.

| Component | Parameters |
|---|---|
| FGSM | `eps=0.1` |
| PGD | `eps=0.1`, `eps_step=0.01`, `max_iter=100` |
| JSMA | `theta=0.1`, `gamma=1.0` |
| NES | `sigma=0.01`, `iterations=200` |
| ZOO | `max_iter=50`, `nb_parallel=1` |
| MLP | committed `MLPIDS` architecture and hyperparameters, unchanged |
| Random Forest | committed `RandomForestIDS`, `n_estimators=200`, `random_state` varied per seed |
| Attacked sample | 1,000 flows drawn by `RandomState(42)`, as in the committed scripts |
| Primary metric | conditional ASR, denominator `n_detected_pre_attack` |

## Seeds, kept as three separate sources

As in round 2, the three seed sources are never conflated, and each table names
which one it varies.

| Source | Use | Values |
|---|---|---|
| target-model training seed | the unit of analysis for Claim B | 0 to 9 (10 per arm) |
| subset-draw seed | the nested ordering in the sweep | 0 to 4 (5 per size) |
| attack seed | stochastic attacks only (NES, ZOO) | 0 to 4 |

FGSM, PGD and JSMA are deterministic given a fixed model and sample set and
therefore take no attack seed.

**Unit of analysis is the retrained model, not the attacked flow.** Any claim
resting on a significance test uses at least 10 training seeds per arm. Reason,
fixed in advance: with 5 against 5 the smallest possible two-sided Mann-Whitney
p is 2/C(10,5) = 0.0079, which cannot survive correction over any realistic
family; with 10 against 10 the floor is 2/C(20,10) = 1.08e-5.

## Families for multiplicity correction, stated before data

Holm-Bonferroni is applied within each family below. Benjamini-Hochberg is
reported alongside as a sensitivity check. Families are fixed here and will not
be redefined after seeing results.

### Family B-confirmatory: the Claim B hardening tests. m = 5.

Exactly these five comparisons, each baseline versus ablated on the untouched
test fold, 10 training seeds per arm:

1. CICIDS2017 MLP, pair chosen on sel_val, versus baseline
2. NSL-KDD RF, MLP-selected pair, versus baseline
3. NSL-KDD RF, pair selected natively for the forest, versus baseline
4. CICIDS2017 RF, MLP-selected pair, versus baseline
5. CICIDS2017 RF, pair selected natively for the forest, versus baseline

Each yields a Welch p and a Mann-Whitney p. Holm is applied within the five
Welch values and, separately, within the five Mann-Whitney values. This family
does not change if ZOO turns out to be unaffordable, because it is defined over
hardening comparisons and not over attacks.

### Family C-exploratory: the random-pair controls. Reported, not decision-bearing.

Twenty randomly chosen Tier-1 pairs per hardening setting, each versus the same
baseline. These form a reference distribution for what an arbitrary pair
achieves, not a set of hypotheses of interest. Benjamini-Hochberg is applied
within each setting and the family is labelled exploratory. No replicate or
does-not-replicate decision rests on it.

### Excluded from every family: the selection phase.

The single-feature and pair ablations measured on sel_val are model selection,
not inference. Their p-values are not computed and not corrected. Stating this
in advance so that the selection phase cannot later be mined for significance.

### No correction applies to Claim A.

Claim A is assessed by Spearman rho with a bootstrap interval, not by a
significance test, so no multiplicity correction is applied to it. Stated
explicitly so that corrected p-values are not demanded for it later.

## Decision rules

### Claim A on a given setting

**Replicates** if both of the following hold.

- **A1, dense attacks scale with size.** For *every* dense attack present in
  that setting, Spearman rho of mean conditional ASR over the ordered nested
  sizes is at least 0.9, and the lower bound of its bootstrap 95% interval
  (resampling subset seeds, recomputing per-size means, recomputing rho, 10,000
  resamples, fixed seed) is above 0.5.
- **A2, the sparse-attack curve is monotone in the nested arm.** For every
  sparse attack present, the nested-arm mean conditional ASR is non-decreasing
  across the ordered sizes, permitting any decrease no larger than one bootstrap
  standard error of that consecutive-size difference.

**Partial** if one of A1 or A2 holds and the other does not, or if A1 holds for
some but not all dense attacks. The specifics are reported: which attacks, which
rho, which interval.

**Does not replicate** if neither holds.

Reported per setting regardless of outcome: mean conditional ASR and bootstrap
95% interval per size and attack, rho with its bootstrap interval, the Tier-1
retention of each cell, and the best-first to worst-first ratio at a fixed size
inside Tier 1 (the composition test).

### Claim B on a given setting

**Replicates** if all three of the following hold.

- **B1.** The reduction factor's bootstrap 95% interval has a lower bound above 3.
- **B2.** The comparison survives Holm within Family B-confirmatory at 0.05 on
  both the Welch and the Mann-Whitney p-value. If only one of the two survives,
  the result is **partial** and both are reported.
- **B3.** Mean aggregate accuracy and mean F1 each change by less than 0.01 in
  absolute terms between baseline and ablated arms.

**Partial** if B1 holds but B2 or B3 does not, or any similar subset. The
specifics are reported.

**Does not replicate** if B1 fails.

Reported per setting regardless of outcome: reduction factor with bootstrap
interval, Welch and Mann-Whitney p raw and Holm-adjusted, Cliff's delta, **the
number of successful evasions behind each ablated rate** so that a near-zero
numerator is visible, the chosen pair's position within the 20 random-pair
reductions, and the full cost table (accuracy, precision, recall, F1, FPR, and
per-class recall with Wilson intervals, flagging any class with fewer than 100
test flows).

**Random-pair comparison, fixed in advance.** The chosen pair counts as clearly
above an arbitrary pair only if its point reduction exceeds the 95th percentile
of the 20 random-pair reductions. If it does not, that is reported plainly as
the chosen pair not being distinguishable from an arbitrary Tier-1 pair.

## Definitions fixed in advance

- **Zero-perturbation floor.** Conditional ASR measured with a no-op attack,
  that is `X_adv = X`. It must be exactly 0.0. It is a pipeline sanity check
  that the conditional denominator and the success test are wired correctly, and
  it is recorded per model in C1.
- **Reduction factor.** Mean baseline conditional ASR divided by mean ablated
  conditional ASR, both over the arm's training seeds. Where the ablated mean is
  zero the factor is infinite and the share of infinite bootstrap resamples is
  reported, as in round 2.
- **Tier-1 retention.** The fraction of a sweep cell's chosen subset that falls
  in Tier 1, recorded per cell so that the upper end of the ratio curve is never
  silently equivalent to no constraint.

## Reporting rules if a claim does not replicate

- The numbers are reported as found, at the top of `SUMMARY.md`.
- No attack parameter, mask size, subset size, seed count or threshold is
  changed after seeing the result.
- If a result contradicts a paper sentence, the sentence is quoted and the
  contradiction stated.
- If any rerun disagrees with a committed number, the run stops and both numbers
  are shown before anything further is done.

## Known blockers at the time of writing

Both are recorded here rather than worked around.

1. **CICIDS2017 is not present in this working copy.** `Datasets/` holds only
   NSL-KDD, and `data/processed/` holds only the two NSL-KDD caches. The
   corrected release has to be downloaded from
   `https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip`
   before C1, C2, C3 or the CICIDS half of C4 can run. The committed
   diagnostics record the expected shape: five CSVs, about 2.10 million rows
   and 91 raw columns, reducing to 82 modelling features.
2. **The CICIDS2017 Tier 2 and Tier 3 assignment is not in this repository.**
   Tier 1 is present and is the 22-feature `MUTABLE_RAW_FEATURES` in
   `adversim/data/cicids2017.py`. `adversim/constraints/tiers.py` is NSL-KDD
   only: it imports NSL-KDD's Tier 1 by name and raises if its Tier 1 and 2
   names are absent from the feature list, so it cannot be applied to CICIDS
   without a CICIDS-specific pool. The counts quoted in the task (22 / 16 / 44)
   do sum to the corrected release's 82 features, so the taxonomy exists
   somewhere in the paper-2 materials, but it is not in this working copy and
   **it will not be reconstructed by guessing**.

   Consequence for the sweep, stated now so the plan is unambiguous: sweep sizes
   4, 8, 12, 16 and 22 draw from Tier 1 alone and are fully specified without
   the missing taxonomy. Sizes 30, 38 and 48 require the Tier 2 and Tier 3
   split and are deferred until the Tier 2 list is supplied.

## Deliverables

- `results/review3/PLAN.md` (this file, committed before any run), `ENV.md`
- `results/review3/EXPERIMENTS.md`, one section per part, each with its table,
  source CSV and a one-line reading note
- `results/review3/*.csv` for every table
- `results/review3/SUMMARY.md`, with what replicated, what did not, which paper
  sentences each result supports or contradicts, and anything that moved a
  committed number
- `results/review3/C5_reconciliation.csv` and its rendered table: one row per
  paper claim tested (Findings 2, 3, 4, 5, 8) and one column per setting, with
  replicate, partial or does not replicate, and the numbers

---

## Amendment 1: attacked-sample size for the Random Forest arm

Recorded on 2026-11-18, after C1's MLP arms and C2's nested sweep were already
complete and committed, and before any Random Forest number was used for any
verdict. The original plan text above is left unchanged; this is an appended
deviation record, not an edit.

**What changed.** PLAN.md froze the attacked sample at 1,000 flows drawn by
`RandomState(42)`. For the Random Forest arm only, that becomes **the first 200
flows of the same draw**. The MLP arm keeps all 1,000. The RF sample is a strict
subset of the MLP sample, so the two arms attack nested sets of flows and differ
only in how many, not in which.

**Why.** `NESAttack.generate` loops per sample and breaks out of its 200
iterations as soon as a flow evades, so its cost is inversely proportional to
its success rate. Measured on this machine, per 1,000 flows:

| Target | NES time | NES conditional ASR |
|---|--:|--:|
| NSL-KDD MLP | about 90 s | 5.9% |
| CICIDS2017 MLP | 2.5 to 21 s | about 98% |
| CICIDS2017 RF | 189 to 324 s | 98.7 to 99.5% |
| NSL-KDD RF | over 90 min, did not complete | low |

The NSL-KDD forest resists, so nearly every flow runs the full 200 iterations
against 200 trees. At 1,000 flows this makes C1's RF arm roughly 10 hours and
C4 roughly 40 to 80 hours, against a budget of about 20 to 25.

**What it costs, stated rather than hidden.** Per-cell Wilson intervals on the
RF arm are about sqrt(5) = 2.2 times wider than on the MLP arm. RF and MLP cells
are therefore not comparable on precision, and no table may place them side by
side without saying so. Nothing else changes: all eight sweep sizes, five subset
seeds, three forests and the full ten training seeds per hardening arm are kept,
so every decision rule in the original plan still applies unmodified.

**Cross-check retained.** CICIDS2017 RF seeds 0 and 1 were measured at the full
1,000 flows before this amendment, giving conditional ASR 99.5% and 98.7%. They
are kept in `results/review3/c1_rf_1000flow_validation.csv` so the 200-flow
estimates for those two models can be checked against a 1,000-flow measurement
of the same models.

**Not changed.** NES's 200 iterations, sigma, the 200-tree forest, the MLP
architecture, every attack parameter, and all decision thresholds remain exactly
as fixed above.
