# AdverSim-IDS

**A constraint-aware adversarial evaluation framework for ML-based Network Intrusion Detection Systems (NIDS).**

AdverSim-IDS benchmarks seven adversarial attack strategies — gradient, black-box, and reinforcement-learning — against ML-based intrusion detectors **under realistic protocol constraints**. Unlike prior benchmarks that perturb physically immutable flow features (and thereby overstate attack success), AdverSim-IDS enforces a per-dataset *feature constraint mask* so that every adversarial example remains a semantically valid network flow.

## Paper

**What Actually Governs Adversarial Vulnerability in ML-Based Network Intrusion
Detection.** Manish Tiwari, Department of Computer Science and Engineering,
GD Goenka University.

arXiv: _preprint pending — link to be added_

## Key features

- **Feature constraint mask** — only attacker-controllable features are perturbed; immutable features are provably never modified (enforced + unit-tested).
- **Seven attacks** — FGSM, PGD, JSMA (white-box), ZOO, NES (black-box query), and **PPO / DQN** reinforcement-learning attackers.
- **`IDSGym`** — a Gymnasium-compatible environment for training RL agents as adversarial attackers (Stable-Baselines3 compatible).
- **Two IDS targets** — a PyTorch MLP and a scikit-learn Random Forest, wrapped for the Adversarial Robustness Toolbox (ART).
- **Two datasets** — NSL-KDD and CICIDS2017.
- **Reproducible** — deterministic, seed-pinned model training; multi-seed attack runs with mean ± SD.

## Install

```bash
pip install -e .
```

## Usage

```bash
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
tests/           constraint-invariant tests
```

## Datasets & models

Datasets and trained model checkpoints are **not** included in the repo (size). Place the
NSL-KDD and CICIDS2017 CSVs under `Datasets/` and train the models with the scripts above;
preprocessing, splits, and the mutable-feature masks are handled automatically.

## Reproducibility

MLP training is seed-pinnable (`MLPIDS.fit(..., seed=42)`) so a released checkpoint reloads
identically. Stochastic attacks are run over multiple seeds and reported as mean ± SD.
