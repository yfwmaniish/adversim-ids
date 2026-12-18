# Reproduction Guide

This is a step-by-step path from a fresh `git clone` to reproducing the results in
`results/`. It is organized in two tiers:

- **Tier 1 (a few hours):** environment setup, dataset acquisition, baseline model
  training, and the core attack suite. This reproduces the headline numbers
  (Table II, the mask ablation, a single-model ratio-sweep pass).
- **Tier 2 (multiple days of compute):** the full set of experiments behind every
  table in `results/paper_tables.md` — the 560-cell ratio sweep, the 420-cell
  three-model sweep, hardening replication, single-feature ablations, query-budget
  caps, and the transferability matrix. Several of these experiments individually
  took 5-20+ hours of wall-clock time in the runs that produced the committed
  results (RL training in particular is the bottleneck). Section 6 gives per-script
  time estimates and, more realistically, explains how to verify the committed
  results without re-running everything.

Every command below is exactly what was used to produce the committed CSVs/MD files
— nothing is approximated or invented. Where a script has many flags, only the ones
that matter for reproduction are shown; run any script with `--help` for the rest.

---

## 1. Clone and environment setup

```bash
git clone https://github.com/yfwmaniish/adversim-ids
cd adversim-ids
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -e .
```

Requires Python >= 3.9. `pyproject.toml` pins exact versions for all 12 dependencies
(torch, scikit-learn, adversarial-robustness-toolbox, stable-baselines3, gymnasium,
pandas, numpy, etc.) rather than ranges — this project hit real behavioral drift in
ART's JSMA implementation across versions during development, so the pins are load
bearing, not just hygiene. Don't relax them without re-verifying JSMA output against
a known-good run.

---

## 2. Get the datasets

The repo does not vendor the datasets (`.gitignore` excludes `Datasets/`,
`data/processed/`, and `models/saved/` — a fresh clone has none of these). Fetch
all three with the bundled downloader, which also records a SHA-256 checksum
manifest for provenance:

```bash
python scripts/fetch_datasets.py
```

This fetches, by default (`--what nsl-kdd,cicids2017,cicids2017-corrected`):

| Dataset | Source | Written to |
|---|---|---|
| NSL-KDD | GitHub mirror (jmnwong/NSL-KDD-Dataset) | `Datasets/archive/KDDTrain+.txt`, `KDDTest+.txt` |
| CICIDS2017 (original) | Hugging Face mirror (c01dsnap/CIC-IDS2017) — UNB's own host now serves an HTML landing page instead of the zip | `Datasets/archive (1)/*.csv` (8 daily CSVs) |
| CICIDS2017 (corrected) | DistriNet/KU Leuven CNS2022 release (Liu et al.) | `Datasets/cicids2017_improved/*.csv` |

A `Datasets/SOURCES.md` manifest is written recording every file's source URL and
sha256 — check it if you want to confirm your download matches what this project
used.

If you'd rather place files manually (e.g. from datasets you already have), those
three paths above are exactly what the loaders expect —
[adversim/data/nslkdd.py](adversim/data/nslkdd.py),
[adversim/data/cicids2017.py](adversim/data/cicids2017.py), and
[adversim/data/cicids2017_corrected.py](adversim/data/cicids2017_corrected.py). The
corrected-CICIDS2017 loader hard-fails with a list of unmapped features rather than
guessing if the schema doesn't match the mutable-feature mask one-to-one, so a
manual copy that doesn't match the expected schema will tell you immediately
instead of silently producing wrong numbers.

---

## 3. Train the baseline models

```bash
python scripts/run_baselines.py --dataset nsl-kdd --split random --seeds 5
python scripts/run_baselines.py --dataset nsl-kdd --split official --seeds 5
python scripts/run_baselines.py --dataset cicids2017 --split random --seeds 5
python scripts/run_baselines.py --dataset cicids2017-corrected --split random --seeds 5
```

Each call trains both RF and MLP from scratch for every seed (`--models rf,mlp` is
the default), appends per-seed rows to `results/baselines_seeds.csv`, and writes the
seed-0 checkpoint to `models/saved/` — that fixed seed-0 checkpoint is the target
every attack script below runs against by default (`--target-seed 0`), matching this
project's convention of holding the IDS constant and varying only attack
randomness. This reproduces Table II (clean accuracy/F1 per dataset/protocol).

To reproduce the **3-model sweep** (Section V-F, Fig. 2) you additionally
need two more independently-trained target checkpoints per dataset/split
(`--save-seed 1`, `--save-seed 2`) — see Section 6.

---

## 4. Run the core attack suite

```bash
python scripts/run_attack_suite.py --dataset nsl-kdd --split random \
    --targets mlp,rf --attacks fgsm,pgd,jsma,zoo,nes,rl_ppo,rl_dqn --seeds 5 \
    --out results/asr_seeds.csv --per-sample-root results/per_sample
```

This is the same script/flags used to produce every `asr_seeds_*.csv` shard
committed under `results/`. Deterministic attacks (FGSM, PGD, JSMA) run once;
stochastic attacks (ZOO, NES, RL/PPO, RL/DQN) run `--seeds` times with different
attack-randomness seeds against the same fixed target. `--persist` (on by default)
writes `X_clean`/`X_adv` arrays per cell to `--per-sample-root`, which is what makes
later re-derivation (conditional ASR, feature-mass distributions, perturbation-norm
comparisons) possible without re-running attacks.

RL attacks are the slow part: `--rl-steps-ppo 150000 --rl-steps-dqn 50000` are the
defaults used throughout this project. On the hardware this project ran on, a full
`--seeds 5` pass across all 7 attacks for one dataset/split/target took on the order
of hours, dominated by RL training rollouts, not inference.

Repeat for `--split official`, `--dataset cicids2017`/`cicids2017-corrected`, and
`--targets mlp` alone / `--targets rf` alone as needed — the exact invocations used
for every committed shard are visible in each `results/*.md` file's "source" /
"provenance" citations.

At this point you have reproduced: baseline accuracy (Table II), a single-model
attack-effectiveness pass, and the raw material for conditional-ASR computation.

---

## 5. Mask ablation (constraint-aware vs. unconstrained)

```bash
python scripts/run_mask_ablation.py --dataset nsl-kdd --split random \
    --n-samples 1000 --seeds 5 --out results/ablation_mask_v2.csv \
    --per-sample-root results/per_sample_ablation
```

Reproduces the headline "constraints matter" comparison (Table V / Finding 1):
attacking the same target with the mutable-feature mask enforced vs. disabled,
same seeds, same n-samples.

---

## 6. Full reproduction map (Tier 2)

Roman numerals (Table II, Fig. 2) refer to the manuscript; letters (Table D) refer to
`results/paper_tables.md`, which keeps the labels of an earlier draft. The table below maps
each result to the script(s) that
produced it, with realistic time estimates based on what this project actually
observed. **A literal from-scratch re-run of everything below is a multi-day
undertaking** — RL training cost dominates, and several sweeps are hundreds of
cells. Two honest paths, in order of recommendation:

1. **Spot-check, don't re-run everything.** The committed `results/*.csv` files are
   the actual data; `results/paper_tables.md` cites its source file for every table.
   Re-running one or two representative cells from a shard and checking they match
   the committed CSV
   (attacks with no stochastic component — FGSM/PGD/JSMA — should match
   bit-for-bit; stochastic ones should match within seed-to-seed variance) is
   normally sufficient to establish the pipeline is faithfully reproducing the
   committed numbers, without paying for the full sweep.
2. **Re-run selectively**, picking the rows you most want to verify, using the exact
   commands below.

| Table / finding | Script(s) | Approx. scope | Notes |
|---|---|---|---|
| Table II — baselines | `run_baselines.py` | 4 dataset/split combos x 5 seeds | Minutes per combo |
| Table V — mask ablation | `run_mask_ablation.py` | 2 combos x 5 seeds x 1000 samples | ~Tier 1, see Section 5 |
| Tables VI/VII, A — ratio sweep (560 cells) | `run_attack_suite.py` swept over mutable-set sizes | 560 cells, 4 attacks each | The largest single sweep in this project; see `RATIO_SWEEP.md` for exact size grid and seed protocol |
| Section V-F, Fig. 2 — 3-model sweep (420 cells) | `run_baselines.py --save-seed {0,1,2}` then `run_attack_suite.py --target-seed {0,1,2}` | 3 independently-trained targets x sweep | `results/MULTI_MODEL_SWEEP.md` gives the per-model breakdown; `results/HARDENING_MULTIMODEL.md` covers the hardening replication on the same three models and labels which seed is the target-training seed vs. attack seed |
| Table VIII, Fig. 4 (`paper_tables.md` Table D) — hardening + single-feature ablations | `scripts/ablation_mask.py`-style retraining with individual features removed from the mutable mask, then `run_attack_suite.py` against each retrained target | 6 conditions x 2 protocols x 5 seeds, retrained from scratch each time (never inference-time masking) | Compare against the 5-seed full-feature baseline, not a single checkpoint — see `results/SELECTION_CRITERION.md` and `scripts/compare_table_d_vs_5seed_baseline.py` for the significance-testing methodology |
| Section VII-B, Fig. 5 (`paper_tables.md` Table E) — query budget | `scripts/measure_queries.py` / `measure_capped.py` (PPO retrained under capped training-query budgets) | Several capped-budget RL retrains | RL training-heavy |
| Table XI, Fig. 6 (`paper_tables.md` Table F) — transferability matrix | `scripts/measure_transfer.py`, `scripts/compute_target_conditional_asr.py` | Cross-target evaluation over already-persisted per-sample arrays where available | `compute_target_conditional_asr.py` is pure inference over persisted arrays — no retraining — see `results/TRANSFERABILITY.md` |
| Table X; Sections VI-B and IX — held-out selection, transport-feature pool, per-family recall, realisability projection, matched comparison | `scripts/review2_*.py` | Experiments B1–B5 plus the statistics pass | Results and the reason they use a re-derived baseline are in `results/review2/EXPERIMENTS.md` and `results/review2/STATS.md` |
| Sections V-G and VI-D, Table IX — CICIDS2017 and Random Forest replication | `scripts/review3_*.py` | Sweep and hardening on CICIDS2017 (MLP and Random Forest) and NSL-KDD (Random Forest), ten training seeds per arm for the hardening test | The analysis plan is `results/review3/PLAN.md`, committed before any measurement; results are in `results/review3/SUMMARY.md` |

For the RL/PPO-transfer-anomaly investigation (NSL-KDD vs. CICIDS2017) and
the perturbation-magnitude/sparsity analysis behind it, `scripts/compare_perturbation_magnitude.py`
and `scripts/compare_ppo_mass_distribution.py` are pure re-derivations from persisted
`per_sample/*/arrays.npz` data — cheap to re-run once the underlying attack suite
cells exist, and a good first thing to reproduce since they cost almost nothing
compared to regenerating the attacks themselves.

---

## 7. What "verifying the results" realistically looks like

If the goal is advisor/reviewer verification of this codebase rather than an
independent from-scratch replication:

- **Read the source citations first.** `results/paper_tables.md` cites its source
  CSV for every table, and the per-topic docs (`results/HARDENING.md`,
  `results/HARDENING_MULTIMODEL.md`, `results/SELECTION_CRITERION.md`,
  `results/TRANSFERABILITY.md`, `RATIO_SWEEP.md`, `results/QUERY_BUDGET.md`)
  document methodology, caveats, and any correction made along the way inline,
  next to the finding it affects. This is usually more informative than a re-run.
- **Re-run Tier 1** (Sections 1-5 above) to confirm the pipeline itself is correct
  and reproducible end-to-end — this is a few hours and touches every core
  component (data loading, constraint mask, both target model types, all attack
  families except capped-budget RL variants).
- **Spot-check Tier 2** by re-running a handful of cells from whichever table
  matters most for review and diffing against the committed CSV, rather than
  reproducing all ~1000+ cells across the full study.
