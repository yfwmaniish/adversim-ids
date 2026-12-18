# AdverSim-IDS

**A constraint-aware adversarial evaluation framework for ML-based Network Intrusion Detection Systems (NIDS).**

AdverSim-IDS benchmarks seven adversarial attack strategies — gradient, black-box, and reinforcement-learning — against ML-based intrusion detectors **under protocol constraints**. Many prior benchmarks perturb flow features an attacker cannot control, which overstates attack success. AdverSim-IDS instead restricts every perturbation to a per-dataset *feature constraint mask* of attacker-controllable features.

## Paper

**Adversarial Vulnerability in Machine-Learning-Based Network Intrusion Detection: The Role of Feature Controllability and Identity**

Aman Anand¹, Manish Tiwari², Yogesh Kumar², Rajat Sharma², Vrinda Sachdeva³, Saurav Tripathi⁴ (corresponding author)

1. Department of Computer Science and Engineering, ITS Engineering College, Greater Noida, India
2. Department of Computer Science and Engineering, GD Goenka University, Gurugram, Haryana, India
3. Department of Computer Science and Engineering, G.L. Bajaj Institute of Technology and Management, Greater Noida, India
4. Department of Computer Science and Engineering, SRM University, Andhra Pradesh, India

**Status:** manuscript under review. Citation details will be added on publication.

**Version used for the paper.** The results reported in the manuscript were produced at commit
[`5474a6b`](https://github.com/yfwmaniish/adversim-ids/tree/5474a6bc60d27c3abd53737c3716725918fa09e2).
To check a number in the paper against the code that produced it, use that commit.

Some documents under `results/` were written against earlier drafts of the paper, which
circulated under the title *What Actually Governs Adversarial Vulnerability in ML-Based Network
Intrusion Detection*, and use that draft's table labels. The map below gives the current
manuscript's numbering.

## Where each result in the paper comes from

| Manuscript | Source in this repository |
|---|---|
| Table I — feature tier assignment | `results/paper_tables.md` (Table 1); mask definition in `adversim/gym_env/constraints.py` |
| Table II — NSL-KDD baselines | `results/baselines_seeds.csv` |
| Tables III–IV — model and attack configurations | `results/paper_tables.md` (Tables 3–4) |
| Section III-C — constraint-enforcement check | `results/diagnostics/epsilon_enforcement.md` |
| Section III-D — one-hot encoder audit | `results/encoder_audit/`, `scripts/encoder_counterfactual.py` |
| Table V — mask ablation | `results/paper_tables.md` (Table 5), `results/ablation_mask_v2_*.csv` |
| Tables VI–VII, Fig. 1 — mutable-ratio sweep | `RATIO_SWEEP.md`, `results/paper_tables.md` (Tables A–B), `results/figures/ratio_sweep.png` |
| Section V-F, Fig. 2 — three independently trained targets | `results/MULTI_MODEL_SWEEP.md`, `results/multi_model_nested_sweep.csv`, `results/figures/multi_model_nested_sweep.png` |
| Sections V-G and VI-D, Table IX — CICIDS2017 and Random Forest replication | `results/review3/` (`PLAN.md` fixed the analysis plan before any measurement; results in `SUMMARY.md` and `EXPERIMENTS.md`) |
| Section VI-A, Fig. 3 — feature hardening | `results/HARDENING.md`, `results/HARDENING_MULTIMODEL.md`, `results/paper_tables.md` (Table C) |
| Section VI-B, Table VIII, Fig. 4 — selecting hardening targets | `results/SELECTION_CRITERION.md`, `results/paper_tables.md` (Table D), `results/review2/EXPERIMENTS.md` (B1 held-out selection, B2 transport-feature pool) |
| Section VI-C — migration | `results/HARDENING.md` (Part 2) |
| Table X — matched attack comparison | `results/review2/b5_matched_*.csv`, `results/review2/EXPERIMENTS.md` |
| Section VII-B, Fig. 5 — query budget | `results/QUERY_BUDGET.md`, `results/figures/query_budget.png` |
| Table XI, Figs. 6–7 — transferability and PPO perturbation mass | `results/TRANSFERABILITY.md`, `results/paper_tables.md` (Table F) |
| Section IX — statistics, platform dependence, per-family recall, realisability projection | `results/review2/STATS.md`, `results/review2/EXPERIMENTS.md` (B3, B4), `results/review3/ENV.md` |

## Key features

- **Feature constraint mask** — only attacker-controllable features are perturbed. The perturbation on every protected feature is held at exactly zero by an elementwise mask, checked by an assertion in `adversim/gym_env/constraints.py` and by the unit tests in `tests/`.
- **Seven attacks** — FGSM, PGD, JSMA (white-box), ZOO, NES (black-box query), and **PPO / DQN** reinforcement-learning attackers.
- **`IDSGym`** — a Gymnasium-compatible environment for training RL agents as adversarial attackers (Stable-Baselines3 compatible).
- **Two IDS targets** — a PyTorch MLP and a scikit-learn Random Forest, wrapped for the Adversarial Robustness Toolbox (ART).
- **Two datasets** — NSL-KDD and CICIDS2017 (original and corrected releases).
- **Multi-seed reporting** — seed-pinned model training; multi-seed attack runs with mean ± SD.

## Install

```bash
pip install -e .
```

Dependency versions are pinned exactly in `pyproject.toml`; see `REPRODUCE.md` before relaxing them.

## Usage

```bash
# Download the datasets (records source and SHA-256 for every file)
python scripts/fetch_datasets.py

# Train IDS models
python scripts/train_nslkdd.py

# Full benchmark (all attacks x models)
python scripts/run_overnight_benchmark.py

# Multi-seed stochastic attacks (mean +/- SD)
python scripts/rerun_seeds.py --seeds 5 --targets mlp --n-samples 1000

# Unconstrained vs. constrained ablation (mask on/off)
python scripts/ablation_mask.py

# Transferability (craft on one model, test on the other)
python scripts/measure_transfer.py

# Query-cost / threat-model realism
python scripts/measure_queries.py
python scripts/measure_capped.py     # ASR vs training-query budget
```

`REPRODUCE.md` gives the full path from a fresh clone to the committed results.

## Repository layout

```
adversim/
  data/          NSL-KDD & CICIDS2017 loaders + preprocessing
  models/        MLP and Random Forest IDS backends
  gym_env/       IDSGym environment + feature constraint mask
  attacks/       FGSM, PGD, JSMA, ZOO, NES, RL (PPO/DQN)
  evaluation/    benchmark runner + metrics
  cli/           command-line interface
scripts/         experiment drivers and measurement tools
results/         committed results, diagnostics and figures behind the paper
tests/           constraint-invariant tests
```

## Datasets and models

Datasets, trained model checkpoints and per-sample adversarial arrays are **not** included in
the repository because of their size. `scripts/fetch_datasets.py` downloads all three datasets
and writes `Datasets/SOURCES.md` with the source URL and SHA-256 of every file:

| Dataset | Original source | Fetched from |
|---|---|---|
| NSL-KDD | Canadian Institute for Cybersecurity, UNB (no longer hosted there) | public mirror, `jmnwong/NSL-KDD-Dataset` |
| CICIDS2017 (original) | Canadian Institute for Cybersecurity, UNB | public mirror of the same CSVs on Hugging Face |
| CICIDS2017 (corrected) | Liu et al., CNS 2022 (imec-DistriNet, KU Leuven) | DistriNet release |

The checkpoints and per-sample arrays behind the paper are available from the corresponding
author on reasonable request.

## Reproducibility

MLP training is seed-pinnable (`MLPIDS.fit(..., seed=42)`), so a saved checkpoint reloads
identically. Retraining on a different machine does **not** reproduce individual checkpoints
exactly: floating-point accumulation differs between platforms and compounds over training.
Five-seed means agree across platforms, but single models do not (manuscript Section IX;
`results/review2/EXPERIMENTS.md`). Compare multi-seed statistics rather than single-model
figures. Stochastic attacks are run over multiple seeds and reported as mean ± SD.

## Citation

If you use this code, please cite the paper above. Full citation details will be added here on
publication.

## License

MIT — see [`LICENSE`](LICENSE).
