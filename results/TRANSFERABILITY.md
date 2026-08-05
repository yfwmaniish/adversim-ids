# Transferability matrix (Part 2)

All 33 cells complete, 0 failures.

## Scope and provenance

- **NSL-KDD: RF-source reused, MLP-source regenerated in a later pass.**
  `results/asr_seeds_rf_parity_random.csv` (RF-source, both directions'
  data) was built under established earlier conventions and NSL-KDD
  was never affected by the CICIDS2017 scaler defect described below,
  so it remains reused, not re-run. **`results/asr_seeds_mlp_random.csv`
  (MLP-source) had never been run with per-sample persistence enabled**,
  so target-side conditional ASR could not be computed for that direction
  — a later pass regenerated all 7 MLP-source attack cells
  (`results/asr_seeds_mlp_random_persisted.csv`) with persistence, and
  confirmed the regenerated source-side figures reproduce the original
  values exactly (see the NSL-KDD section below).
- **CICIDS2017 (both releases): partially reused, partially fresh.**
  `results/asr_seeds_cic_{orig,corr}_{mlp,rf}.csv` (FGSM/PGD/JSMA/NES)
  already existed under the corrected (MinMaxScaler) pipeline — verified
  against `results/diagnostics/epsilon_enforcement.md` (max|delta|=0.1000
  exactly, not the old StandardScaler-clip signature) — and are reused.
  **ZOO and RL (PPO/DQN) had never been run on CICIDS2017 in either
  release, under any pipeline** — these cells are new, both directions, 5
  seeds, `results/asr_seeds_cic_{orig,corr}_zoo.csv` and
  `results/asr_seeds_cic_{orig,corr}_{mlp,rf}_rl.csv`.
- **RF-source RL on CICIDS2017 (both releases) is 2 seeds, not 5** — a
  wall-clock-driven reduction, disclosed explicitly, not silently. Measured
  cost: PPO training against Random Forest runs at RF's per-query inference
  speed (RF is the bottleneck, not the attack), observed at 686-6600
  seconds *per seed* in these runs (compare ~550-980s/seed for
  the identical training against MLP) — 5 seeds x 2 releases x
  (PPO + DQN) would have cost approximately 20 hours. 2 seeds was chosen as
  a bounded compromise; per-seed values are reported so the reader can see
  the actual spread rather than a smoothed mean.
- **Gradient attacks (FGSM, PGD, JSMA) are inapplicable when RF is the
  source model**, by construction — IBM ART's `FastGradientMethod`,
  `ProjectedGradientDescent` and `SaliencyMapMethod` all require a
  differentiable classifier, which `RandomForestIDS` is not. Recorded
  explicitly as N/A rows below, not omitted silently.

## Metric correction applied

Transfer rate = target ASR / source ASR breaks down at small denominators
(a 0.6% source ASR and a 0.6% target ASR yields a meaningless "100%
transfer"). **Absolute target ASR is reported as the primary figure in
every row. The ratio is computed only where source ASR exceeds 5%,
and marked "undefined" below that floor.**

---

## Full matrix

All figures are 5-seed mean ± SD unless noted (deterministic attacks —
FGSM, PGD, JSMA — are single, reproducible runs; RF-source RL on CICIDS2017
is 2 seeds, flagged inline).

### NSL-KDD (random split)

**MLP-source cells (all 7 attacks) newly generated in a later pass** with
per-sample persistence — previously unavailable (this section's original
version marked all 7 MLP-source rows "unavailable"; see "Scope and
provenance" above, now updated). RF-source cells reused from earlier runs,
unchanged. All figures below are **conditional** ASR (source and target),
aligning with `paper_tables.md` Table F and the metric-alignment convention —
this supersedes an earlier version of this table, which reported **raw**
target ASR (e.g. FGSM 5.20%→2.60%) predating the target-conditional
computation. Reproduction check (Part 1): every regenerated
source-side figure matches the previously recorded values from
`results/asr_seeds_mlp_random.csv` exactly (deterministic attacks
bit-identical, all stochastic-attack means identical to 2 decimal places) —
no discrepancy.

**MLP source → RF target**

| Attack | Source cond. ASR | Target cond. ASR | Transfer ratio |
|---|--:|--:|--:|
| FGSM | 5.23% (single run) | 2.41% (single run) | 46.1% |
| PGD | 4.72% (single run) | 2.21% (single run) | undefined (source ≤5%) |
| JSMA | 14.87% (single run) | 0.10% (single run) | 0.7% |
| NES | 6.27% ± 0.06 | 2.55% ± 0.14 | 40.7% |
| ZOO | 0.20% ± 0.07 | 0.06% ± 0.08 | undefined (source ≤5%) |
| RL/PPO | 100.00% ± 0.00 | 2.39% ± 0.08 | **2.4%** |
| RL/DQN | 36.52% ± 8.27 | 0.12% ± 0.10 | **0.3%** |

**RF source → MLP target** (reused, unchanged from earlier runs)

| Attack | Source cond. ASR | Target cond. ASR | Transfer ratio |
|---|--:|--:|--:|
| FGSM | N/A — RF not differentiable | — | — |
| PGD | N/A — RF not differentiable | — | — |
| JSMA | N/A — RF not differentiable | — | — |
| NES | 3.13% ± 0.30 | 0.87% ± 0.27 | undefined (source ≤5%) |
| ZOO | 0.00% ± 0.00 | 0.00% ± 0.00 | undefined (source ≤5%) |
| RL/PPO | 63.67% ± 3.17 | 4.63% ± 4.27 | **7.3%** |
| RL/DQN | 0.07% ± 0.15 | 1.81% ± 1.39 | undefined (source ≤5%) |

**NSL-KDD pattern, corrected:** the dense/sparse split partially
replicates, not cleanly. Sparse attacks (JSMA, ZOO, RL/DQN) transfer poorly
in both directions, consistent with CICIDS2017. Dense attacks are mixed:
FGSM and NES transfer at 40-46% (mlp→rf) — much worse than CICIDS2017's
98-105%, but still clearly better than the sparse attacks on the same
dataset, so the qualitative ordering holds. **RL/PPO breaks the pattern
within NSL-KDD itself**: the strongest attack by far (100% source, both
directions) transfers at only 2.4% (mlp→rf) / 7.3% (rf→mlp) — *worse* than
FGSM/NES on the same dataset, same direction, despite being nominally
dense and despite this not being explainable by attack strength (it is the
strongest attack measured anywhere in this matrix). Investigated directly
below.

### CICIDS2017, original release

**MLP source → RF target**

| Attack | Source (MLP) ASR | Target (RF) ASR | Transfer ratio |
|---|--:|--:|--:|
| FGSM | 82.20% | 81.60% | **99.3%** |
| PGD | 82.00% | 86.40% | **105.4%** (target > source) |
| JSMA | 28.60% | 0.40% | **1.4%** |
| NES | 68.56% ± 0.09 | 68.00% ± 0.24 | **99.2%** |
| ZOO | 12.32% ± 0.69 | 0.60% ± 0.10 | **4.9%** |
| RL/PPO | 100.00% ± 0.00 | 98.02% ± 0.38 | **98.0%** |
| RL/DQN | 67.24% ± 14.06 | 0.68% ± 0.48 | **1.0%** |

**RF source → MLP target**

| Attack | Source (RF) ASR | Target (MLP) ASR | Transfer ratio |
|---|--:|--:|--:|
| FGSM | N/A — RF not differentiable | — | — |
| PGD | N/A — RF not differentiable | — | — |
| JSMA | N/A — RF not differentiable | — | — |
| NES | 99.93% ± 0.15 | 32.20% ± 0.96 | **32.2%** |
| ZOO | 3.87% ± 1.37 | 21.13% ± 1.99 | undefined (source < 5%) |
| RL/PPO | 100.00% ± 0.00 (n=2) | 85.50% ± 3.07 (n=2) | **85.5%** |
| RL/DQN | 47.83% ± 7.31 (n=2) | 84.00% ± 13.67 (n=2) | **175.6%** (target > source) |

### CICIDS2017, corrected release

**MLP source → RF target**

| Attack | Source (MLP) ASR | Target (RF) ASR | Transfer ratio |
|---|--:|--:|--:|
| FGSM | 99.60% | 98.00% | **98.4%** |
| PGD | 99.60% | 76.60% | **76.9%** |
| JSMA | 36.40% | 0.00% | **0.0%** |
| NES | 98.80% ± 0.14 | 59.40% ± 2.48 | **60.1%** |
| ZOO | 2.48% ± 0.37 | 0.00% ± 0.00 | undefined (source < 5%) |
| RL/PPO | 100.00% ± 0.00 | 96.20% ± 1.44 | **96.2%** |
| RL/DQN | 86.98% ± 12.84 | 0.00% ± 0.00 | **0.0%** |

**RF source → MLP target**

| Attack | Source (RF) ASR | Target (MLP) ASR | Transfer ratio |
|---|--:|--:|--:|
| FGSM | N/A — RF not differentiable | — | — |
| PGD | N/A — RF not differentiable | — | — |
| JSMA | N/A — RF not differentiable | — | — |
| NES | 99.60% ± 0.15 | 16.80% ± 2.34 | **16.9%** |
| ZOO | 0.00% ± 0.00 | 16.60% ± 2.14 | undefined (source < 5%) |
| RL/PPO | 99.83% ± 0.24 (n=2) | 98.17% ± 0.71 (n=2) | **98.3%** |
| RL/DQN | 65.50% ± 40.31 (n=2) | 85.83% ± 13.44 (n=2) | **131.0%** (target > source) |

---

## Does "stronger attacks transfer worse" hold on corrected data?

**Only partially — the claim needs narrowing, not confirming as written.**

- **NSL-KDD supports it cleanly** (mlp→rf direction): the strongest attacks
  (RL/PPO, RL/DQN) have the lowest transfer ratios; weaker gradient/NES
  attacks transfer several times better.
- **CICIDS2017 (both releases) does not support it as a strength-ranking
  claim.** On CICIDS, transfer splits by attack *mechanism*, not by source
  ASR magnitude: FGSM, PGD, NES and RL/PPO — all attacks that spend their
  perturbation budget as a dense, roughly uniform move across every mutable
  feature — transfer at 60-105% regardless of how strong they are against
  the source model. RL/PPO is simultaneously the *strongest* attack tested
  (100% source ASR, every dataset) and one of the *best*-transferring
  (96-98% on CICIDS) — the direct opposite of the NSL-KDD pattern, and a
  direct counterexample to "stronger transfers worse" taken as a universal
  law. Meanwhile JSMA (sparse, saliency-targeted) and RL/DQN (discrete
  per-feature bins) transfer at 0-5% on CICIDS regardless of source
  strength — RL/DQN is often a *stronger* source attack than JSMA on
  CICIDS (e.g. corrected release: 86.98% vs. 36.40%) yet both transfer
  near zero.
- **A genuinely counterintuitive result, reported rather than smoothed
  over:** RL/DQN's transfer ratio *exceeds 100%* on CICIDS2017 in both
  directions where source ASR is well above the 5% floor (RF→MLP,
  original: 175.6%; corrected: 131.0%) — the adversarial examples DQN
  crafts against RF are *more* effective against MLP than against DQN's
  own training target. This is not a metric artifact (both source ASRs are
  well clear of the 5% floor, 47.83% and 65.50%); it is a genuine
  cross-model transfer effect, and it directly contradicts "stronger
  attacks transfer worse" from the opposite direction — here a
  *moderate*-strength source attack transfers better than its own source
  performance would predict.

**Revised claim the data supports:** transfer quality on this project's
datasets tracks *how the perturbation is distributed* (dense/generic vs.
sparse/targeted), not simply how strong the attack is against its source
model. **Update:** with the full NSL-KDD MLP-source matrix now
available, this holds *directionally* within NSL-KDD (sparse attacks
transfer worse than dense ones there too) but not as cleanly as the
original phrasing suggested — RL/PPO is a dense attack that transfers
nearly as poorly as the sparse attacks on NSL-KDD specifically (2.4%,
comparable to JSMA's 0.7% and DQN's 0.3%, far below FGSM/NES's 40-46%).
See "The RL/PPO anomaly on NSL-KDD" immediately below for the investigation
and resolution. The claim as a general law still breaks once CICIDS2017 is
included (PPO transfers at 96-105% there), and the paper's Section VII-D
claim should be restated in terms of perturbation mechanism — now more
precisely, in terms of *measured perturbation concentration* rather than
an attack's nominal dense/sparse classification, since PPO's nominal
classification (dense) does not match its measured behaviour on NSL-KDD.

## The RL/PPO anomaly on NSL-KDD (Part 2)

Two candidate explanations, tested directly against the persisted arrays
from Part 1 (no new attack runs):

### Hypothesis 1: perturbation magnitude — refuted

NSL-KDD's controllable surface (13.1%, 16 features) is smaller than
CICIDS2017's (26.8-28.2%, 22 features), so the hypothesis was that
perturbations might be too small to carry across a different decision
boundary. L2 is reported both raw and as a fraction of the maximum
possible L2 under the epsilon budget for a fully-saturated single-step
perturbation (`eps * sqrt(n_mutable)` — this normalisation is exact for
FGSM/PGD, which are actually bounded by it; NES/RL/JSMA are not
single-step-eps-bounded and can exceed it, which is itself informative,
not an error). Source: `results/perturbation_magnitude_comparison.csv`
(`scripts/compare_perturbation_magnitude.py`, reading `l2`/`linf` directly
from the attack-suite shards — no new experiments).

| Dataset | Attack | Mean L2 | L2 as fraction of budget ceiling | Mean Linf |
|---|---|--:|--:|--:|
| NSL-KDD | FGSM | 0.281 | 0.704 | 0.100 |
| NSL-KDD | NES | 0.013 | 0.032 | 0.009 |
| NSL-KDD | RL/DQN | 0.620 | 1.551 | 0.553 |
| **NSL-KDD** | **RL/PPO** | **1.128** | **2.819** | **0.464** |
| CICIDS2017 (orig.) | FGSM | 0.354 | 0.755 | 0.089 |
| CICIDS2017 (orig.) | NES | 0.149 | 0.318 | 0.086 |
| CICIDS2017 (orig.) | RL/DQN | 0.206 | 0.440 | 0.205 |
| **CICIDS2017 (orig.)** | **RL/PPO** | **0.403** | **0.859** | **0.105** |

**Refuted, and in the wrong direction to explain the anomaly.** NSL-KDD's
PPO perturbation is **larger** relative to the nominal budget ceiling
(2.82×) than CICIDS2017's PPO (0.86×) — PPO moves samples nearly 3.3× as
far, in normalised terms, on the dataset where it transfers worse. If
magnitude alone governed transfer, this should make NSL-KDD's PPO transfer
*better*, not worse. It does not. The same pattern holds for RL/DQN
(1.55× on NSL-KDD vs. 0.44× on CICIDS2017 — also larger, also transfers
worse). Magnitude does not explain the anomaly and should not be invoked.

### Hypothesis 2: perturbation sparsity in practice — supported, with an important qualification

PPO is nominally dense (its action space adjusts every mutable feature
continuously), but its *learned policy* could concentrate its actual
perturbation mass on a few features regardless. Computed with the same
`feature_weights()` metric used for JSMA elsewhere in this project (mean
|delta| per mutable feature, normalised to a mass fraction), on the
persisted `X_clean`/`X_adv` arrays from the MLP-source PPO cells on both
datasets (`scripts/compare_ppo_mass_distribution.py`,
`results/ppo_mass_distribution.csv`):

| Dataset | Top-5 features (mass share) | Top-2 concentration | Features with >1% mass | Normalised entropy | Gini |
|---|---|--:|--:|--:|--:|
| NSL-KDD | `num_root` 16.50%, `num_access_files` 16.50%, `su_attempted` 16.18%, `logged_in` 14.88%, `num_shells` 10.27% | 33.0% | 11 of 16 | **0.776** | **0.567** |
| CICIDS2017 (orig.) | `feature_3` 6.48%, `feature_5` 6.46%, `feature_9` 6.35%, `feature_6` 6.19%, `feature_14` 5.81% | 12.9% | 22 of 22 | **0.990** | **0.139** |
| (reference) NSL-KDD JSMA, model 0 | `num_root` 70.06%, `logged_in` 17.19%, `num_access_files` 12.01% | 87.3% | 3 of 16 | 0.307 | 0.883 |

(Normalised entropy: 1.0 = perfectly uniform across all mutable features,
0 = fully concentrated on one. Gini: 0 = uniform, 1 = fully concentrated.)

**NSL-KDD's PPO is measurably, quantifiably more concentrated than
CICIDS2017's PPO — entropy 0.776 vs. 0.990, Gini 0.567 vs. 0.139 — and its
top individual features are exactly the two JSMA depends on
(`num_root`, `num_access_files`), plus `su_attempted` and `logged_in` close
behind.** CICIDS2017's PPO, by contrast, is close to perfectly uniform
(entropy 0.990, every one of 22 features carrying meaningful mass). This
is real, measured support for the sparsity/target-specificity hypothesis:
NSL-KDD's PPO has learned to lean on the same small set of high-leverage,
model-specific features that make JSMA fail to transfer, even while
technically touching every mutable feature.

**The qualification: NSL-KDD PPO is not "effectively sparse" in JSMA's
sense — it sits at an intermediate point, and the transfer penalty is
disproportionate to how concentrated it actually is.** Its entropy (0.776)
sits much closer to CICIDS2017's near-uniform PPO (0.990) than to JSMA's
sparse concentration (0.307); 11 of its 16 features carry non-trivial mass,
not 2-3. Yet its transfer rate (2.4%) is close to JSMA's (0.7%) and far
from CICIDS2017 PPO's (96-98%) — a modest, partial departure from
uniformity produces a transfer penalty nearly as severe as full
concentration does. This suggests the relationship between perturbation
concentration and cross-architecture transfer is not smooth but closer to
a threshold: once a perturbation leans on *any* meaningfully
model-specific direction, transfer degrades sharply, rather than
degrading in proportion to how concentrated the perturbation is. This is
an inference from two data points on the concentration axis (NSL-KDD PPO,
CICIDS2017 PPO) plus JSMA as a third reference and should be treated as a
hypothesis for future work, not an established dose-response.

### Plain statement: does the target-geometry account hold on NSL-KDD?

**Holds, with the anomaly explained rather than contradicting it.** The
magnitude hypothesis is cleanly refuted. The sparsity hypothesis is
supported by a direct, quantified measurement: NSL-KDD's PPO policy is
significantly more concentrated (lower entropy, higher Gini) than its
CICIDS2017 counterpart, and concentrates specifically on JSMA's own
dependency features. The account's core claim — that transfer tracks
perturbation concentration, not nominal attack category — is *strengthened*
by this finding, not weakened: PPO's dense *classification* was the thing
that was wrong for NSL-KDD, not the concentration-governs-transfer account
itself. What remains genuinely open is why PPO's NSL-KDD policy learned a
more concentrated solution than its CICIDS2017 counterpart in the first
place (plausibly related to NSL-KDD's much smaller mutable surface — 16
vs. 22 features — making a few high-leverage features easier for the RL
agent to discover and exploit, but this is not tested here and would
require a dedicated experiment).

## The architectural-diversity recommendation

Poor transfer is still real and still supports architectural diversity as
a *cost-raising* measure — in every cell above except the FGSM/PGD/NES/PPO
"dense-perturbation" cluster on CICIDS2017, transfer is well under 50%,
often under 5%, meaning an attacker who only has white-box access to one
architecture cannot assume their solution works against a second one.
What the corrected, complete matrix narrows is *why*: it is not simply
"stronger attacks are more model-specific" — the dense/continuous attacks
that are also the strongest (RL/PPO, essentially always at or near 100%
source ASR) are among the *best*-transferring on CICIDS2017. The
recommendation to use architectural diversity stands; the mechanistic
justification in the paper needs to shift from "attack strength predicts
transfer" to "perturbation sparsity/mechanism predicts transfer."

## Optional ensemble check: skipped

Training a PPO agent against a combined-ensemble target (suppression
requires both models to agree on benign) was assessed and skipped. It
requires a new Gym environment wrapper (querying both models per step and
combining their verdicts) rather than a straightforward rerun of an
existing procedure, and — based on measured PPO training
costs (11-110 minutes per seed against a single model, highly variable) —
building and validating that environment plus running it would plausibly
exceed a reasonable few-hours cutoff for an optional check. The
caveat in the paper (architectural diversity recommended on the strength of
poor pairwise transfer, ensemble-adversary training not directly evaluated)
stands as written.
