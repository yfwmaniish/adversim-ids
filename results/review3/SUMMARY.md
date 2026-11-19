# Round 3 summary: replicating the sweep and the hardening on CICIDS2017 and Random Forest

Status: **complete.** C0 through C5 are measured, analysed and committed: both
forest sweeps, both selections, all three hardening evaluations, the C5
reconciliation table and `EXPERIMENTS.md`. The last job, the random-pair
control, has now landed: 20 pairs at 5 seeds, Family C-exploratory under
Benjamini-Hochberg, a reference distribution for what an arbitrary Tier 1 pair
achieves. No verdict in this document rested on it and none changed when it
arrived. Section 1.11 reports what it found and section 6 records its cost.

**Claim A replicates in its dense half on both new architectures and both
datasets. Claim B does not replicate in any of the five settings tested, the
only setting in which it holds being the one it was derived in.** The headline
table in section 1 gives the deciding number for each, and section 1.10 gives
the full Claim B picture in one table. Every number below
names the CSV it comes from, under `results/review3/`.

The design was fixed in `PLAN.md` and committed before any number was seen.
No threshold, attack parameter, mask size or sample size was changed after a
result was known. Where that was impossible, it is said so here explicitly.

---

## 1. Contradictions, nulls and partial results

These come first because the brief asks for them first, not because they
outweigh the positive results.

**The headline verdicts, so they are not buried in the detail below.**

| claim | setting | verdict | the number that decides it |
|---|---|---|---|
| A | CICIDS2017 MLP | partial (1.1) | rho 0.93 over all 8 sizes, FGSM fails |
| A | CICIDS2017 RF | partial, dense half only (1.3) | rho 0.994, CI [0.976, 0.994] |
| A | NSL-KDD RF | partial, dense half only (1.3) | rho 1.000, CI [1.000, 1.000] |
| B | CICIDS2017 MLP | **does not replicate** (1.7) | 3.39x, CI lower bound 2.09, rule needs 3 |
| B | CICIDS2017 RF, MLP pair | **does not replicate** (1.8) | 1.0015x, CI [0.9985, 1.0045], contains 1 |
| B | CICIDS2017 RF, native pair | **does not replicate** (1.8) | 1.0289x, CI [1.012, 1.049] |
| B | NSL-KDD RF, MLP pair | **does not replicate** (1.9) | 1.11x, CI [0.96, 1.26], contains 1 |
| B | NSL-KDD RF, native pair | **does not replicate** (1.9) | 1.85x, CI [1.55, 2.21], rule needs 3 |

Claim A survives on both architectures and both datasets in its dense half and
fails only in the saturated tail. Claim B, the hardening claim, does not
replicate anywhere it has so far been tested outside the original NSL-KDD MLP
setting. That is the central negative finding of the round.

### 1.1 Claim A does not fully replicate on CICIDS2017 with an MLP: PARTIAL

`c2_claimA_verdict.csv`. A1 (every dense attack scales with size) fails; A2
(the sparse curve is monotone) passes. The single failure is FGSM:

| attack | rho | bootstrap 95% CI | pre-registered rule |
|---|--:|---|:-:|
| fgsm | 0.830 | [0.830, 0.939] | FAIL |
| pgd | 0.939 | [0.873, 0.939] | pass |
| nes | 1.000 | [0.976, 1.000] | pass |

The rule was rho >= 0.9 with a bootstrap lower bound above 0.5, and FGSM misses
it in the decision range. `c2_rho.csv` also carries the two narrower ranges
that `PLAN.md` pre-registered as context, and they locate the failure precisely:

| attack | all 8 sizes (decision) | Tier 1 only (4 to 22) | excluding extension (4 to 38) |
|---|--:|--:|--:|
| fgsm | 0.830 FAIL | 1.000 pass | 0.964 pass |
| pgd | 0.939 pass | 1.000 pass | 0.964 pass |
| nes | 1.000 pass | 1.000 pass | 1.000 pass |

Every dense attack, FGSM included, passes the rule in both narrower ranges. The
whole of the failure lives in the saturated tail above Tier 1. FGSM's curve
(`c2_cells_summary.csv`) runs 27.56, 82.99, 97.11, 99.21, 99.6333, 99.6333,
99.6333, 99.6266 percent across sizes 4 to 48: a 71.65pp rise over the first
four sizes, then three sizes pinned at exactly 99.6333% and a final dip of
0.0067pp. Spearman sees half the points as tied and is tie-penalised, which is
what drags rho to 0.830.

On that dip, stated carefully because an earlier description of it in this
repository was wrong. It is 0.0067pp between sizes 38 and 48, against a
bootstrap standard error of 0.0060pp on that step, so it is about 1.12 standard
errors: marginally *larger* than one SE, not smaller. Commit f450183's message
and an earlier draft of `EXPERIMENTS.md` described it as smaller than its own
standard error. That was incorrect and is corrected here and in the regenerated
`EXPERIMENTS.md`, whose text is now computed from `c2_monotonicity.csv` rather
than hand-written so it cannot drift again. The underlying number, -0.0067pp,
has not changed and no committed number was altered. In absolute terms the dip
is a few thousandths of a percentage point on an ASR above 99%, which is the
noise floor, but it does not lie inside the error bar.

**The verdict stands as a failure of the pre-registered rule, not explained
away.** The decision range is all eight sizes because that is the literal
reading of `PLAN.md`, and it was not narrowed after the fact to rescue FGSM. The
saturation diagnostic is reported alongside the verdict and did not change it.
The threshold stayed where `PLAN.md` put it.

### 1.2 The dense half of Finding 3 is contradicted on CICIDS2017

`c2_composition.csv`. Finding 3 says dense attacks scale with *how many*
features are controllable and sparse attacks with *which*. On CICIDS2017 the
sparse half is confirmed sharply and the dense half is contradicted: the dense
attacks show the *largest* composition effects, not the smallest.

Best-first against worst-first, at sizes inside Tier 1:

| size | fgsm | pgd | nes | jsma |
|--:|--:|--:|--:|--:|
| 4 | 55.2x | 83.2x | 1.82x | infinite (17.7% vs 0.0%) |
| 8 | 16.4x | 71.4x | 1.13x | infinite (17.7% vs 0.0%) |
| 12 | 2.88x | 9.34x | 1.08x | infinite (17.7% vs 0.0%) |
| 16 | 1.13x | 1.03x | 1.01x | infinite (17.7% vs 0.0%) |

One caveat that strengthens rather than weakens the reading. The dense ratios
decay with size partly because the two arms are forced to overlap: any two
16-subsets of a 22-feature Tier 1 pool share at least 10 features, so the arms
must converge by size 16 whatever the attack does. The dense evidence is
therefore strongest at size 4, where the arms are disjoint. JSMA, by contrast,
stays at exactly 17.7% against 0.0% even at size 16, where the two arms share at
least ten of their sixteen features. The sparse result survives the overlap that
erases the dense one.

### 1.3 Claim A on the forest is partial for a structural reason, not a measured one

`c4_claimA_verdict.csv`. The dense half passes decisively on CICIDS2017 (see
2.1). The sparse half cannot be tested at all: the paper's sparse attacks are
JSMA, ZOO and RL-DQN; JSMA needs input gradients and does not apply to a
forest, and ZOO was not affordable at this sample size. The analyser records
`A2_testable = False` and caps the verdict at "partial (dense half only)".

**A2 is not failed in the forest settings, it is untestable.** Scoring an absent
test as a pass would turn absence of evidence into a replication.

### 1.4 The selection procedure the paper prescribes is wrong twice over on this dataset

`c3_selection_phase.csv`, now complete: all six singles and all six pairs.
Both problems below are criticisms of the paper's *selection criterion*, not of
its conclusion. The intervention it ends up with is still tested on the
untouched test fold, and that test is what decides Claim B.

**Problem one: perturbation mass does not predict ablation effect.**

| dropped (rank by JSMA mass) | mass share | sel_val conditional ASR | reduction |
|---|--:|--:|--:|
| Bwd Packet Length Min (1st) | 42.8% | 22.83% | 1.06x |
| Flow IAT Min (2nd) | 42.3% | 1.78% | **13.54x** |
| Total Length of Fwd Packets (3rd) | 9.6% | 28.27% | 0.85x |
| Fwd Packet Length Std (4th) | 3.0% | 13.46% | 1.79x |
| Flow Bytes/s (5th) | 2.3% | 13.11% | 1.84x |
| Fwd IAT Std (6th) | 0.0% | 28.13% | 0.86x |

Baseline 24.11%. The two top-ranked features carry near-identical shares of
JSMA's perturbation mass, 42.8% against 42.3%, and their ablations differ by a
factor of thirteen. Two singles (Total Length of Fwd Packets, Fwd IAT Std) leave
JSMA slightly *stronger* than no intervention at all. Mass identifies where the
attack pushes; it does not identify what the attack depends on. The
shortlist-then-ablate procedure still finds a strong intervention, but it finds
it by ablating and remeasuring, and the ranking that the shortlist step is built
on contributes almost nothing to that.

**This half is a replication, not a discovery, and should be credited as one.**
Round 2 already established it on NSL-KDD and committed it to
`results/paper_tables.md` line 302: `logged_in` carries 17.19% of the mass
against `num_access_files` at 12.01%, and the higher-mass feature is the less
reliable hardening target. What round 3 adds is that the effect reappears on a
second dataset with a disjoint feature space, and in a sharper form. On NSL-KDD
the ranking was at least right at the top, since `num_root` held 70.06% of the
mass and gave the largest single-feature reduction at 13.45x. On CICIDS2017 even
that fails: the top-mass feature gives 1.06x. So mass ranking is not merely a
noisy predictor of ablation benefit, it can be wrong about its own first
choice.

**Problem two: the best pair is weaker than the best single.**

| pair | sel_val conditional ASR | reduction |
|---|--:|--:|
| Flow IAT Min + Fwd Packet Length Std | 2.46% | **9.79x** (chosen) |
| Flow IAT Min + Bwd Packet Length Min | 2.98% | 8.08x |
| Flow IAT Min + Flow Bytes/s | 5.92% | 4.07x |
| Fwd Packet Length Std + Bwd Packet Length Min | 16.80% | 1.43x |
| Flow Bytes/s + Bwd Packet Length Min | 18.25% | 1.32x |
| Flow Bytes/s + Fwd Packet Length Std | 19.79% | 1.22x |

No pair reaches `Flow IAT Min` alone at 13.54x. Every second feature added to it
makes the suppression weaker: 13.54x falls to 9.79x, 8.08x, then 4.07x. Removing
*more* of the attack's input surface makes the attack *more* successful, which
the paper's monotone intuition does not allow for. The likely mechanism is that
the ablated model is a different model, not the same model with a feature
masked: dropping a second column changes what the retrained MLP learns, and on
CICIDS2017 it appears to retrain into a shape JSMA finds easier. That is a
hypothesis, not a measured claim, and nothing here tests it.

**This half is genuinely new, but the precedent is narrower than it looks.**
That *some* pair can be worse than a single was already visible on NSL-KDD in
`results/paper_tables.md`: pair A (`num_root + logged_in`) gives 8.81x where
`num_root` alone gives 13.45x. What was not visible is the *best* pair losing.
On NSL-KDD the procedure still found pair B at 740.74x, fifty-five times better
than any single, so the prescription to use a pair was richly vindicated there
and the pair-A regression looked like a bad second choice. On CICIDS2017 there is
no pair B. Every pair loses to the best single, so the step itself, not the
choice within it, is what fails. The claim this round can support is that
pairing is dataset-dependent and was validated on exactly one dataset; it is
not that pairing never helps.

What this does *not* license is switching the reported intervention to the
single. PLAN.md fixes the rule as best-pair-on-sel_val, the rule selected
`Flow IAT Min + Fwd Packet Length Std`, and that pair is what the test fold
judges. Changing the unit from a pair to a single after seeing which wins is
exactly the post-hoc re-tuning the round forbids. The honest report is that the
paper's "ablate the best pair" step costs it a 13.54x intervention and reports a
9.79x one, and that a pre-registered single-feature arm would have been the
better design.

A guard for the opposite outcome was written into the renderer *before* any of
these ablations existed, so that its threshold could not be chosen after the
fact: had no candidate exceeded 1.5x, `EXPERIMENTS.md` would have stated that
the selected pair is the best of a set of nulls rather than a tested
intervention. It did not fire.

### 1.5 On the CICIDS2017 forest, the hardening procedure finds nothing: the pool is a set of nulls

`c4_selection_cicids.csv`. The native selection ran the full pre-registered
procedure on a held-out slice of the training partition, never the test fold:
rank Tier 1 features by NES perturbation mass, ablate the top four singly,
ablate the best pairs, pick by sel_val alone. Baseline NES on sel_val is
99.833%. The entire pool:

| dropped | sel_val ablated % | reduction |
|---|--:|--:|
| Fwd Packet Length Max | 99.500 | 1.00x |
| Total Backward Packets | 99.500 | 1.00x |
| Total Length of Fwd Packets | 99.333 | 1.01x |
| Total Length of Bwd Packets | 99.000 | 1.01x |
| Total Length of Bwd Packets + Total Length of Fwd Packets | 99.000 | 1.01x |
| **Total Length of Bwd Packets + Fwd Packet Length Max** | 89.167 | **1.12x** |
| Total Length of Fwd Packets + Fwd Packet Length Max | 99.833 | 1.00x |

Nothing in the pool exceeds 1.5x. The selected pair is the best of a set of
nulls, not a promising intervention that then failed, and the test-fold
evaluation should be read that way. `EXPERIMENTS.md` says so in those words. Section
2.4 shows this null was predicted in advance by a pre-registered measure.

**Disclosure about that guard.** The 1.5x null-pool threshold was fixed for the
C3 section before any CICIDS ablation existed. The copy of the guard that now
covers the C4 sections was added *after* seeing this pool. The threshold was
carried over unchanged rather than chosen now, but the extension is post hoc and
is flagged as such here and in the rendered document.

### 1.6 The forest arms cannot test Claim B's premise, only its intervention

Claim B is a statement about a *sparse* attack: removing the few features a
sparse attack depends on suppresses it. No sparse attack applies to a forest,
so the two forest arms of Family B-confirmatory necessarily substitute NES,
which is dense. `PLAN.md` enumerated those arms as Family B members and that is
not being revised after the fact; they are measured and reported as planned.

But what they test is narrower than Claim B as the paper states it. They ask
whether ablating a small number of features suppresses a *dense* attack, and
Claim B never asserted that it would. A null in the forest arms is therefore
weak evidence against Claim B, and 1.5's null should not be read as refuting it.
The arms that genuinely test Claim B are the MLP ones, where JSMA is available.
Section 2.4 quantifies the gap: NES needs eight features to hold half its
perturbation mass, JSMA needs two.

---

### 1.7 Claim B does not replicate on CICIDS2017 with an MLP: the effect is real, significant, cheap, and too small

`c3_reduction.csv`. The pair the pre-registered rule selected,
`Flow IAT Min + Fwd Packet Length Std`, on the untouched test fold, with 10
baseline and 10 ablated models trained in the same run on the same machine:

| quantity | value |
|---|--:|
| baseline conditional ASR | 27.87% (SD 7.90) |
| ablated conditional ASR | 8.23% (SD 7.52) |
| reduction | **3.39x, bootstrap 95% CI [2.09, 6.55]** |
| Welch p | 2.1e-05 |
| Mann-Whitney p | 7.7e-04 |
| Cliff's delta | -0.90 |
| change in accuracy / F1 / FPR | all about 1e-05 |

`PLAN.md` requires the bootstrap lower bound to exceed 3. It is 2.09. **B1
fails and Claim B does not replicate in this setting.** No attack parameter,
mask size or threshold was changed after this was known.

The verdict deserves care rather than a flat "failed", because three of the four
things one would want are present. The separation is not in doubt at
p = 2.1e-05 with Cliff's delta -0.90, meaning 9 of every 10 baseline-ablated
model pairs are ordered the expected way. The cost passes B3 with room to spare:
accuracy, F1 and FPR all move by about one part in a hundred thousand, so the
intervention is effectively free. What fails is magnitude. The paper claims a
large factor; the measured factor is three, and the interval reaches down to
two.

**The interval's width is the substantive finding.** Per-seed evasion counts in
the ablated arm are 249, 77, 54, 89, 150, 23, 8, 25, 24, 122: a thirty-fold
spread across retrainings of one architecture on one dataset with one attack.
This is visible only because the unit of analysis is the retrained model rather
than the attacked flow. A single ablated checkpoint, which is how the original
result was obtained, could have landed anywhere in that range and reported
anything from about 1.4x to about 45x. The paper's large factor is not
necessarily wrong so much as unidentifiable from one checkpoint.

**The optimism gap is what holding out the test fold is for.** Selection
measured 9.79x for this pair on sel_val; the test fold gives 3.39x. The
selection estimate was optimistic by a factor of 2.9, which is the expected
direction for a pair chosen as the best of six on the same fold that measures
it, and is the reason the test fold was never touched during selection.

Per-class recall for all 27 classes with Wilson intervals is in
`c3_per_class_recall.csv`. Ten classes have fewer than 100 test flows and are
flagged there, the smallest being `FTP-Patator - Attempted` and
`Web Attack - SQL Injection - Attempted` at one flow each. Their intervals span
most of the unit interval and support no per-class conclusion in either
direction.

One thing this setting does settle, because the brief asked for it to be said
only if the data supported it: CICIDS2017 features are flow statistics, not
host-audit content features, so the content-feature objection does not apply to
this result. The intervention here removes a timing statistic and a packet-size
dispersion statistic, and it still produces a real if modest effect. The
objection is therefore answered, but what it is answered with is a 3.39x
reduction, not a large one.

### 1.8 Neither forest pair works on CICIDS2017, and the MLP pair does not transfer

`c4_reduction_cicids.csv`, 10 forests per arm, NES on 200 flows.

| arm | pair | reduction | 95% CI | Welch p |
|---|---|--:|---|--:|
| MLP-selected | `Flow IAT Min + Fwd Packet Length Std` | 1.0015x | [0.9985, 1.0045] | 0.34 |
| RF-native | `Total Length of Bwd Packets + Fwd Packet Length Max` | 1.0289x | [1.0122, 1.0490] | 0.0146 |

**The MLP-selected pair does not transfer.** Its interval contains 1 and its
p-value is 0.34. A pair that suppresses JSMA by 3.39x on the MLP does nothing
measurable to NES on a forest trained on the same data. The brief asked for this
to be reported honestly either way, and that is the answer.

**The forest's own pair is significant and useless, which is worth separating.**
Welch p = 0.0146, Mann-Whitney p = 0.0095, Cliff's delta -0.67: the test
comfortably detects the drop from 99.6% to 96.8%. The drop is worth 2.9% of the
attack. With B1 requiring a lower bound above 3 and the whole interval sitting
below 1.05, Claim B does not replicate here on any reading. This is a clean
example of a statistically detectable effect with no practical content, and it is
only distinguishable as such because the reduction factor and its interval are
reported alongside the p-value rather than instead of it.

Neither result is a surprise and neither is explained after the fact. The
concentration measure fixed in `PLAN.md` was applied to this shortlist before
these ablations ran and predicted both: NES against the CICIDS2017 forest has
normalised entropy 0.9738 and needs 8 of 22 features to hold half its
perturbation mass, so no two-feature ablation can suppress it. Section 1.5
recorded this pool as a set of nulls on that basis while the evaluation was still
pending. It is now measured, and it is null.

There is also a reason this arm cannot say much more, and it is not about the
hardening method. NES already succeeds on 99.6% of detected flows against this
forest. There is almost no headroom for an ablation to take away. The finding
there is how defenceless the CICIDS2017 forest is against a query attack, which
section 4 takes up.

### 1.9 On the NSL-KDD forest, the paper's own headline pair does not transfer, and the forest's own pair falls short on magnitude

`c4_reduction_nslkdd.csv`, 10 forests per arm, NES on 200 flows, baseline reused
from C1 which is the identical arm.

| arm | pair | reduction | 95% CI | Welch p | Cliff's delta |
|---|---|--:|---|--:|--:|
| MLP-selected | `num_root + num_access_files` | 1.11x | [0.96, 1.26] | 0.16 | -0.43 |
| RF-native | `duration + dst_bytes` | **1.85x** | [1.55, 2.21] | 2.4e-06 | -0.93 |

**The MLP-selected pair does not transfer, and this is the sharpest version of
that finding in the round.** The pair is `num_root + num_access_files`, the
paper's pair B, which reaches 740.74x against the MLP on this same dataset
(`results/paper_tables.md`). Against a forest trained on the same data it gives
1.11x with an interval containing 1 and p = 0.16. In counts: 50 successful
evasions out of 2000 become 45. A hardening pair selected for one architecture
carries essentially nothing to another on the same data.

**The forest's own pair is the strongest forest result in the round and still
fails.** 1.85x with the interval excluding 1, Welch p = 2.4e-06, Cliff's delta
-0.93, at a cost of 0.00022 in accuracy. B1 requires a bootstrap lower bound
above 3 and the whole interval sits below 2.21, so Claim B does not replicate
here. But unlike the CICIDS2017 forest arms, this one fails with a real effect
rather than with the absence of one: 50 evasions become 27, and the per-seed
counts of 3, 2, 3, 2, 4, 2, 3, 3, 2, 3 against a 2.5% baseline separate almost
perfectly because between-forest variance is very small.

One observation that cuts against the tidy story, recorded because it does.
Selection measured 1.50x for this pair on sel_val and the test fold gives 1.85x,
so the held-out estimate came out *larger*. On the CICIDS2017 MLP it went the
other way, 9.79x down to 3.39x. That is one case in each direction from a single
pair each, so it supports no claim about the direction of selection bias, and it
is not evidence that selection is unbiased either.

### 1.10 The full Claim B picture: five settings, no replications

All five are now measured. None satisfies B1.

| setting | pair | reduction | 95% CI | why it fails |
|---|---|--:|---|---|
| CICIDS2017 MLP | `Flow IAT Min + Fwd Packet Length Std` | 3.39x | [2.09, 6.55] | lower bound 2.09, rule needs 3 |
| CICIDS2017 RF | MLP-selected | 1.0015x | [0.9985, 1.0045] | interval contains 1 |
| CICIDS2017 RF | native | 1.0289x | [1.012, 1.049] | significant, worth 2.9% of the attack |
| NSL-KDD RF | MLP-selected (paper's pair B) | 1.11x | [0.96, 1.26] | interval contains 1 |
| NSL-KDD RF | native | 1.85x | [1.55, 2.21] | significant, upper bound 2.21 |

The original setting, NSL-KDD with an MLP, is the only one in which the claim
holds, and it is the setting the claim was derived in. That is the single most
important sentence in this document.

Three distinct failure modes are visible and they should not be conflated. On
the CICIDS2017 MLP the mechanism works and the magnitude is a third of what is
claimed. On both forests the premise fails for the headroom reasons in section
4.1. And across architectures the selected feature pair does not transfer at
all, which is a separate finding from either.

### 1.11 The random-pair control clears the selection procedure of arbitrariness, and points at one feature rather than a pair

Family C-exploratory under Benjamini-Hochberg by `PLAN.md`. No verdict above or
below depends on it. Sources: `c3_random_pair_control.csv` for the run, and
`c3_control_pairs.csv` and `c3_control_summary.csv` from
`scripts/review3_c3_control_analyse.py`.

Twenty randomly chosen Tier 1 pairs at 5 training seeds each, against the same
10-seed baseline the C3 evaluation used. The reduction distribution runs from
0.94x to 4.58x, median 1.41x, 95th percentile 2.17x.

**The one pre-registered question it was built to answer comes back positive.**
`PLAN.md` says the chosen pair counts as clearly above an arbitrary pair only
if it exceeds the 95th percentile of this distribution. It does: 3.39x against
2.17x, beaten by 1 of 20 random pairs. So the shortlist-then-ablate procedure
is finding something real rather than drawing a pair out of a hat. That matters
because section 1.4 criticises the procedure on two other grounds, and this is
the one test it passes.

**It cannot rescue Claim B, and was never able to.** None of the 20 control
pairs clears B1's bound of a bootstrap lower bound above 3, and neither does
the chosen pair at 2.09. Two control pairs reach BH q < 0.05 within the
setting, which only confirms that a significant but small reduction is easy to
come by on this dataset. The verdict in section 1.7 stands unchanged.

**The result worth carrying forward is one the control was not designed to
find.** Exactly one of the 20 random pairs contains `Flow IAT Min`, the
stronger half of the chosen pair, and that pair ranks 1 of 20 at 4.58x
[2.50, 15.18]. It is the only control pair to beat the chosen pair, and it
pairs `Flow IAT Min` with `Fwd IAT Std`, which the selection phase measured at
0.86x on its own, which is to say worse than useless. Set beside the selection
phase in `c3_selection_phase.csv`, where `Flow IAT Min` alone scores 13.54x
against 9.79x for the chosen pair and 1.79x for `Fwd Packet Length Std` alone,
the reduction looks like the work of a single feature that a second feature
does nothing to improve and may dilute.

Three reasons that is a direction and not a finding. The control is 5 seeds per
pair, below this round's 10-seed bar for anything resting on a significance
test. The selection-phase numbers are excluded from every family by `PLAN.md`
and cannot carry an inference. And the family is exploratory by prior
registration, fixed before any of this was seen. The honest statement is that
two independent lines of evidence, one of them inadmissible, point the same
way, and that a 10-seed single-feature arm would settle it. That arm was not
pre-registered, so it belongs to a next round.

## 2. What replicated

### 2.1 Claim A, dense half, on both forests: the cleanest evidence in the round

`c4_sweep_cicids_merged.csv`, `c4_sweep_nslkdd_merged.csv`, `c4_rho.csv`,
`c4_cells_summary.csv`. Both sweeps complete: 3 independently trained forests x
5 subset seeds x 8 sizes on CICIDS2017 (120 cells) and x 7 sizes on NSL-KDD
(105 cells), NES throughout.

CICIDS2017, conditional ASR %:

| size | 4 | 8 | 12 | 16 | 22 | 30 | 38 | 48 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| | 0.00 | 1.57 | 30.77 | 83.37 | 99.40 | 99.93 | 100.00 | 100.00 |

rho = 0.994, bootstrap 95% CI [0.976, 0.994].

NSL-KDD, conditional ASR %:

| size | 4 | 8 | 12 | 16 | 24 | 32 | 48 |
|---|--:|--:|--:|--:|--:|--:|--:|
| | 0.47 | 1.53 | 2.33 | 2.60 | 5.10 | 8.93 | 22.03 |

**rho = 1.000, bootstrap 95% CI [1.000, 1.000]**, with 99.03% of bootstrap
resamples returning rho exactly 1. This is the strongest single piece of
evidence anywhere in round 3. Every one of the 13 consecutive steps across both
datasets is non-decreasing (`c4_monotonicity.csv`), with zero violations.

Two things make these two curves complementary rather than redundant.

CICIDS2017's rho is 0.994 rather than 1.000 only because sizes 38 and 48 are
tied at exactly 100.00%, which is the *same* tie penalty that cost FGSM the rule
in section 1.1. Here it costs 0.006 of rho; there it was decisive. The
difference is headroom, not goodness of fit. `c4_saturation.csv` carries this
for both datasets.

NSL-KDD has the opposite character and is the more informative of the two for
this claim. It never saturates: it reaches only 22.03% at size 48 and its
steepest rise, +13.10pp, is the final step, so the curve is still climbing when
the sweep ends. A monotone relationship measured over a range where the attack
is nowhere near its ceiling is better evidence for "vulnerability rises with the
controllable ratio" than one measured against a ceiling, because no part of the
ordering is forced by saturation.

It is also worth stating what the NSL-KDD curve rules out, since it is the
artefact the brief asked about. Tier 1 retention *falls* across this curve, from
1.00 at sizes 4 through 16 to 0.667, 0.500 and 0.333 at sizes 24, 32 and 48
(`c4_tier_retention.csv`), while conditional ASR rises the whole way. So the
rise cannot be an artefact of accumulating Tier 1 features: the proportion of
Tier 1 content is dropping precisely where the attack is gaining the most.

### 2.2 Finding 4 replicates with a caveat

`c2_tier_retention.csv`. The nested and random orderings do diverge as the
paper says. But part of the divergence is tier dilution rather than ordering:
at size 48 the nested arm retains 22 Tier 1 features (retention 0.458) while
the random arm retains 11.6 (0.242), and best-first 15.0 (0.312), worst-first
10.0 (0.208). The arms are not drawing equally defensible features, so the
comparison is not purely about ordering. Answering the brief's question
directly: **yes, the random arm shows the same artefact of falling Tier 1
retention**, more strongly than the nested arm.

### 2.3 The sparse half of Finding 3 replicates sharply

See 1.2. JSMA is 17.7% under best-first and 0.0% under worst-first at *every*
size from 4 to 16, entirely flat in size. On this dataset a sparse attack's
success is a function of which features it is given and not at all of how many.

### 2.4 The pre-registered concentration measure confirms the paper's own dense/sparse labels, and predicts the forest null

`c_concentration.csv`. `PLAN.md` fixed normalised entropy and Gini of
per-feature perturbation mass, the paper's own method from
`results/TRANSFERABILITY.md`, as the way to check a nominal dense or sparse
label rather than trust it. Applied to the two shortlists the hardening arms
actually selected from, over the same 22 Tier 1 features:

| arm | nominal label | normalised entropy | Gini | top-2 mass share | half the mass in |
|---|---|--:|--:|--:|--:|
| CICIDS2017 MLP, JSMA | sparse | 0.3703 | 0.8821 | 85.1% | **2** of 22 |
| CICIDS2017 RF, NES | dense | 0.9738 | 0.2149 | 18.3% | **8** of 22 |

The labels hold up. JSMA puts 85% of its perturbation mass in two features;
NES's mass is nearly uniform, with no single feature holding a tenth of it.

This is the result that makes 1.5 interpretable. Claim B presumes there *are* a
few features the attack depends on, which is a statement about concentration. An
attack spreading its mass evenly cannot be suppressed by any small ablation,
whatever the ablation. So the forest pool topping out at 1.12x is the predicted
outcome and not a surprise, and it was predicted by a measure fixed before any
ablation ran. The null is explained rather than excused, and it is weak evidence
against Claim B for the reason given in 1.6: the precondition Claim B assumes
does not hold for the only attack a forest permits.

### 2.5 Finding 8 replicates on new ground, and it is the only claim that does

Finding 8 states that single-target-model adversarial evaluation is not
reproducible for sparse attacks: hold architecture, hyperparameters, data and
code constant, vary only the training seed, and conditional ASR moves a long
way. On NSL-KDD with an MLP the paper reports 14.87 / 26.51 / 40.82% across
three seeds at size 16, a 2.75x range
(`results/MULTI_MODEL_SWEEP.md` line 183).

It replicates on CICIDS2017, on a different dataset, with more seeds, and it
replicates in the direction that makes evaluation harder rather than easier.
JSMA conditional ASR on the full feature set, 10 training seeds, everything
else held fixed (`c3_per_seed.csv`, baseline arm):

| statistic | value |
|---|--:|
| lowest seed | 17.70% |
| highest seed | 43.49% |
| span | 25.79 pp |
| ratio | 2.46x |

The ten values are 17.70, 20.52, 22.80, 24.52, 24.92, 26.25, 28.90, 32.10,
37.50 and 43.49%. This is the same phenomenon at the same magnitude on a
dataset the finding was not derived from, and it is worth stating that it is
the one claim in this round that strengthens rather than weakens on
replication. It is also the reason this round uses 10 training seeds per arm
and reports the retrained model as the unit of analysis: a single-model number
in this setting carries a 2.5x ambiguity before any attack is run.

On both forests the sparse half is untestable, for the same structural reason
that caps Claim A at its dense half: no sparse attack applies to a forest, so
there is nothing in scope to vary. The dense substitute is reported in
`c5_reconciliation.csv` and labelled as a substitute. It splits in a way that
matters. The forest baseline arms barely move, 1.50 to 3.00% on NSL-KDD and
99.00 to 100.00% on CICIDS2017 (`c4_per_seed_{nslkdd,cicids}.csv`), because
both are pinned against the floor and the ceiling of section 4.1 and seed
variation has nowhere to go. Where the forest does have headroom, mid-sweep,
seed choice moves NES by up to 22.5 pp on NSL-KDD and 32.0 pp on CICIDS2017 at
an identical feature subset, on 5 of 35 and 9 of 40 subsets respectively
(`c4_sweep_{nslkdd,cicids}_merged.csv`, three model seeds per subset). So the
instability is not an MLP artefact; it appears wherever there is room for it to
appear.

---

## 3. The central methodological finding, which is new in this round

`c1_baseline_summary_cicids.csv`, `c1_baseline_summary_nslkdd.csv`. 10 training
seeds per architecture per dataset. Spread is given as range divided by mean, so
the metrics are comparable to each other:

| metric | CICIDS2017 MLP | NSL-KDD MLP |
|---|--:|--:|
| accuracy | 0.13% | 0.08% |
| f1 | 0.27% | 0.08% |
| NES conditional ASR (dense) | 2.76% | 15.44% |
| JSMA conditional ASR (sparse) | **92.52%** | **120.57%** |

JSMA's conditional ASR ranges 17.70% to 43.49% across ten CICIDS2017 models and
7.94% to 31.12% across ten NSL-KDD models, while accuracy moves in the fourth
decimal place. **Sparse-attack conditional ASR is a high-variance per-model
property; dense-attack ASR and every accuracy metric are not.** This holds on
two datasets with disjoint feature spaces.

This matters beyond round 3: it supplies a mechanism for round 2's finding that
committed checkpoints did not reproduce across machines. A single-checkpoint
sparse-attack number is not a property of the architecture or the dataset, it is
a property of that one trained model. It is also the reason the brief's
requirement of ten training seeds per arm was the right call.

## 4. Random Forest robustness is a property of the dataset, not the architecture

`c1_baseline_summary_*.csv`. NES conditional ASR against a 200-tree forest:
**2.50%** on NSL-KDD (range 1.5 to 3.0) against **99.60%** on CICIDS2017 (range
99.0 to 100.0). The same architecture, the same attack, the same parameters, and
a 40-fold difference in outcome. Any sentence of the form "the forest is more
robust" needs its dataset attached.

The CICIDS2017 forests are also nearly deterministic across `random_state`:
accuracy SD 1.7e-06, spread 0.0005% of the mean.

### 4.1 Both forest settings fail Claim B's premise, for exactly opposite reasons

This is the clearest thing the forest arms establish, and it is a statement
about measurability rather than about the hardening method.

| setting | NES conditional ASR | best candidate in the selection pool | why the pool is a null |
|---|--:|--:|---|
| CICIDS2017 RF | 99.6% | 1.12x (`c4_selection_cicids.csv`) | the attack already succeeds almost always, so there is no headroom to remove |
| NSL-KDD RF | 3.0% | 1.50x (`c4_selection_nslkdd.csv`) | the attack barely succeeds at all, so there is almost nothing left to remove |

A hardening claim needs an attack that is neither already defeated nor already
unstoppable. Neither forest setting provides one, and the two miss in opposite
directions, which is why neither can be rescued by running more seeds.

The NSL-KDD side deserves its absolute numbers rather than its ratios. A sel_val
baseline of 3.0% on a 200-flow sample is six successful evasions. The chosen
pair's per-seed values of 2.0%, 1.5% and 2.5% are four, three and five flows. A
1.50x reduction here is six flows becoming four. Nothing in that pool is
distinguishable from sampling noise at this sample size, and reporting it as a
reduction factor without the counts behind it would be misleading.

One boundary case, stated rather than left implicit. The null-pool guard fixed
for C3 fires when the best candidate is strictly below 1.5x. The NSL-KDD forest
pool tops out at exactly 1.50x, so the guard does not fire on its own threshold.
The threshold was set before any of this was measured and is not being moved
now, so the guard stays as written and this section carries the reading it would
otherwise have printed.

What this does *not* say is that forests cannot be hardened, or that Claim B is
false for forests. It says this round cannot test it on either dataset, because
measuring a suppression factor requires a baseline with room to fall. Section
1.6 records the related and separate limitation that Claim B is a claim about a
*sparse* attack, and no sparse attack applies to a forest at all.

## 5. Anything that moved a committed number

Three things moved one. All three were shown in both forms and authorised
before being applied, none is a result, and none changes a verdict. They are
listed first; what did not move follows.

### 5.1 Each dataset now has its own bootstrap stream, which moved 13 CICIDS cells

`review3_c4_analyse.py` used one RNG across both datasets, so every NSL-KDD
draw advanced the stream before CICIDS2017 was reached. That made the
CICIDS2017 interval endpoints a function of how many NSL-KDD cells existed,
which is not reproducible: analysing one dataset alone gave different CICIDS
numbers than analysing both. The stream is now keyed on the dataset name, so
the output is independent of the other dataset and of the loop order.

Four bootstrap diagnostics moved, 13 cells in all, every one inside resampling
noise:

| file | column | cells | largest move |
|---|---|--:|--:|
| `c4_cells_summary.csv` | `boot_lo_pct` | 3 | +0.167 pp |
| `c4_cells_summary.csv` | `boot_hi_pct` | 2 | -0.200 pp |
| `c4_rho.csv` | `share_rho_exactly_1` | 2 | +0.0043 |
| `c4_monotonicity.csv` | `boot_se_pp` | 6 | -0.101 pp |

Nothing decision-bearing moved. The CICIDS2017 `rho`, `boot_lo` and `boot_hi`
columns of `c4_rho.csv` are bit-identical to the committed values, `meets_A1`
is unchanged on all 3 of its CICIDS rows, `ok_non_decreasing` is unchanged on
all 7 CICIDS rows of `c4_monotonicity.csv`, and the CICIDS2017 row of
`c4_claimA_verdict.csv` is identical on all 17 columns. Point estimates never
used the RNG at all.

The NSL-KDD rows of the same six tables also changed, for a different and
already reported reason: that sweep went from 39 to 105 cells. Its verdict
moves from "pending (sweep incomplete)" to partial, and its NES rho interval
tightens from [0.991, 1.000] to [1.000, 1.000] on an unchanged point estimate
of 1.000.

### 5.2 The float-precision repair, which moved 327 values and no finding

pandas' default CSV float parser is fast but not correctly rounded. The resume
paths in C3 and C4 read their own committed output and wrote it back, so every
reused row was degraded by one unit in the last place each time. The fix is an
exact reader (`review3_common.read_results_csv`,
`float_precision="round_trip"`) at all 13 read-back sites.

Re-merging with it repaired 254 values in `c4_sweep_cicids_merged.csv` and 73
in the 39 shared rows of `c4_sweep_nslkdd_merged.csv`, all in
`normalised_entropy`, `gini` and `linf_mean`, none above 1.2e-16 relative. Both
merged files now agree with their committed shards on every value under an
exact parse. `asr_conditional` was never affected, so no rho, mean,
consecutive-size difference or verdict ever depended on the repair. The raw
dataset loaders keep the default parser deliberately: they are parsed the same
way on every run and so are self-consistent, and switching them would move real
numbers.

### 5.3 One estimate was corrected, which is not a measurement

Section 6 previously estimated the random-pair control at about 21 h. That
figure was written a priori, before the C3 evaluation had been timed. The
measured cost is 11.75 h, so the a-priori estimate was 1.8x too pessimistic.
The derivation is in section 6 and rests on the `secs` column of
`c3_per_seed.csv`. An estimate is not a result, but it was committed, so the
correction is recorded here rather than quietly applied.

The control has since finished and the corrected estimate held. Measured cost
over all 100 real runs is 11.81 h at a mean of 425.2 s per run, against the
committed 11.75 h at 423.1 s: an error of 0.5%. Source
`c3_control_runtime_summary.csv`, lifted from the run log by
`scripts/review3_c3_control_runtime.py`, because the control phase persists only
aggregates per pair and never a `secs` column, and a rerun cannot recover the
timings now that every checkpoint is cached. Two cautions for anyone reusing
the figure. The per-run distribution is far wider than the evaluation's: sd
326.6 s against 49.2, median 311.5 s, min 186 s, max 3102 s, so the close
agreement of the totals is the law of large numbers over 100 runs and not a
tight per-run prediction. And the total is compute, not wall clock: the job
needed three launches after two process deaths, which cost no compute because
cached checkpoints replay in about 1 s, but did stretch the elapsed time.

### 5.4 What did not move

Beyond the three above, no committed number changed. The shard merge was
verified not to alter the committed C1 CSVs (`git diff` on
`c1_baseline_{nslkdd,cicids}.csv` and both summaries is empty).

One *description* of a committed number was wrong and is corrected, which is a
different thing and is recorded here rather than quietly fixed. Commit
f450183's message says FGSM's largest step-to-step decrease is smaller than its
own bootstrap standard error. It is about 1.12 standard errors, so marginally
larger. The number itself (-0.0067pp) is unchanged and correct in the CSVs; only
my characterisation of it was wrong. Section 1.1 gives the corrected statement.
A commit message cannot be edited without rewriting history, so the correction
lives here and in the regenerated `EXPERIMENTS.md`, where the sentence is now
computed from `c2_monotonicity.csv` instead of hand-written.

One performance fix was made inside this round's own helper (`train_rf` now fits with several
threads and predicts single-threaded, a 2.4x inference saving) and it changes no
result, because a forest is determined by `n_estimators` and `random_state`,
neither of which it touches.

One deviation from `PLAN.md` is on the record, approved in advance and
recorded as an amendment rather than an edit:

- Amendment 1: the Random Forest arm attacks 200 of the 1000-flow
  `RandomState(42)` draw, a strict subset, because NES against a forest that
  resists runs its full 200 iterations per flow. The cost is stated there: RF
  Wilson intervals are about 2.2x wider, and RF and MLP cells are not comparable
  on precision.

## 6. State of every job

| item | state | cost |
|---|---|---|
| C3 selection on CICIDS2017 MLP | **done**, all 6 singles and 6 pairs (section 1.4) | complete |
| C3 test-fold evaluation, 10 + 10 seeds | **done: 3.39x, B1 fails** (section 1.7) | complete |
| C3 random-pair control, 20 pairs at 5 seeds | **done: chosen pair clears the 95th percentile, 3.39x against 2.17x** (section 1.11), exploratory, no verdict rested on it | 11.81 h actual against 11.75 h estimated |
| C4 CICIDS2017 forest selection | **done, and a null** (section 1.5) | complete |
| C4 CICIDS2017 forest evaluation | **done: both arms null** (section 1.8) | complete |
| C4 NSL-KDD forest sweep | **done: 105 of 105, rho 1.000 CI [1.000, 1.000]** | complete |
| C4 NSL-KDD forest selection | **done: whole pool a null, best 1.50x** (section 4.1) | complete |
| C4 NSL-KDD forest evaluation | **done: 1.11x MLP pair, 1.85x native** (section 1.9) | complete |
| C5 reconciliation table | **done: 6 rows, no blank cell** (`c5_reconciliation.csv`) | complete |
| `EXPERIMENTS.md` | **done: 550 lines, no pending block** | complete |

The control's cost is measured, not estimated. The C3 evaluation recorded per
seed wall clock in the `secs` column of `c3_per_seed.csv`: the ablated arm
costs 423.1 s per seed (sd 49.2, min 356.0, max 517.0, n = 10) and the
full-feature arm 1.5 s. The 280x gap is not the attack, it is training. The
baseline arm reuses the C1 checkpoints and the ablated arm has to fit a fresh
model, and that cost does not depend on which pair is dropped, so the figure
transfers to arbitrary pairs. The control is 20 pairs at 5 seeds, 100 ablated
runs, reusing the committed baseline rather than refitting it: 11.75 h, with
9.9 to 14.4 h at the observed per-run minimum and maximum.

Two notes on how the control is to be read, written before it landed and
unchanged by what it found. It is Family C-exploratory under Benjamini-Hochberg
by `PLAN.md`, so no replicate or does-not-replicate decision rests on it; it
supplies the reference distribution for `PLAN.md`'s question of whether the
chosen pair clears the 95th percentile of an arbitrary pair, and section 1.11
reports that it does. And its baseline is the 10 same-machine models from the
C3 evaluation in this session, not a committed cross-machine checkpoint, so it
is consistent with this round's rule that every comparison is between arms
trained on one machine.

The control needed three launches to finish, which is an operational note
rather than a result but is recorded because it affected nothing and could
easily be mistaken for something that did. The first two worker processes were
killed by console control events delivered when the harness session that
spawned them tore down, after 3 and 9 of 20 pairs. Neither loss cost compute:
`arm()` reuses the per-seed checkpoints under `models/saved/`, so a restart
replays finished runs at about 1 s each, and pairs recomputed after a restart
came back bit-identical on all 9 columns. The third launch, detached through
`cmd /c start /B` so the child ignores those events, ran to completion with
exit code 0. The 100 real runs and their timings are in
`c3_control_runtime.csv`.

The forest estimates are not guesses. NES against an NSL-KDD forest costs a
measured mean of 1217 s per cell over all 105 cells (min 820, max 2419),
because the forest resists and NES therefore runs its full 200 iterations on
every flow rather than breaking early. The CICIDS2017 forest is the opposite
case: NES succeeds almost immediately, so a cell costs about 10 s there and the
expense is forest training instead.

The NSL-KDD forest sweep is now complete and strictly increasing across all
seven sizes: 0.47%, 1.53%, 2.33%, 2.60%, 5.10%, 8.93%, 22.03%
(`c4_cells_summary.csv`). Its verdict was withheld until all 105 cells existed
and is reported in section 2.1.

## 7. Two things the repository could not supply

**Finding 5 and Finding 8, now supplied.** The repository has no enumerated
findings list. Finding 5 was recoverable only in part from
`results/paper_tables.md` lines 294 to 299, and the string "Finding 8" appears
nowhere in it. Both statements were supplied verbatim as part of the round-3
decisions, and `c5_reconciliation.csv` records for each row whether it came
from the repository or from that decision, and which repository text does and
does not corroborate a supplied number.

One supplied number could not be checked. Finding 8's first span, 14.87 to
40.82%, is corroborated at `results/MULTI_MODEL_SWEEP.md` line 183 and
`results/HARDENING_MULTIMODEL.md` lines 24 to 26. Its second-platform span,
13.15 to 31.12% across five seeds, appears nowhere in the repository. It is
recorded in the table as unchecked rather than as evidence, and nothing in this
document rests on it.

Finding 5 turned out to be two claims in one sentence pair, so it is reported
as two rows: the suppression claim, and the claim that one fixed prescription
carries to models it was not derived from. They do not land the same way. The
second is also exactly the brief's C4 transfer question, so the two are
reported together rather than twice.

**The content-feature objection, which the data supports only in its weak
form.** The brief notes that CICIDS2017 features are flow statistics rather
than host-audit content features, and asks for that to be said only if the data
supports it. The C3 evaluation has now run, so it can be answered rather than
deferred, and the answer is split.

The weak form holds. JSMA's perturbation mass on CICIDS2017 is less
concentrated than on NSL-KDD: the top feature holds 42.79% of it here
(`c_concentration.csv`) against `num_root`'s 70.06% there
(`results/HARDENING_MULTIMODEL.md` line 24), and the achievable reduction is
correspondingly smaller, 3.39x against 740.74x. Less mass on one feature, less
to gain by removing it.

The strong form does not. It is not true that flow statistics lack a small
dependent set. On CICIDS2017, 2 features hold half of JSMA's mass, only 5 carry
any mass at all, normalised entropy is 0.370 and Gini 0.882, and the
pre-registered Claim B precondition is met (`c_concentration.csv`,
`claimB_precondition_met = True`). The best single feature reaches 13.54x on
sel_val (`c3_selection_phase.csv`). So the objection explains part of the
magnitude gap, but it cannot be used to argue that the dataset was unsuited to
the test. The test was feasible here and the claim fell short on its own terms.
