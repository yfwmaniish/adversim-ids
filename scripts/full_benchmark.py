"""Full AdverSim Benchmark — All attacks × Both models.

Gradient attacks (FGSM, PGD, JSMA, ZOO) -> MLP only (require ART wrapper)
Black-box attacks (NES)                  -> Both RF and MLP
RL attacks (PPO, DQN)                    -> Both RF and MLP (train separate agents)
"""
import sys
import time
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path

from adversim.data.nslkdd import NSLKDDDataset
from adversim.models.random_forest import RandomForestIDS
from adversim.models.mlp import MLPIDS
from adversim.gym_env.constraints import FeatureConstraints
from adversim.evaluation.metrics import (
    attack_success_rate,
    perturbation_distance,
    transferability_score,
    feature_importance_shift,
)

# ── Config ──────────────────────────────────────────────────
N_SAMPLES = 500       # Attack samples per evaluation
RL_TIMESTEPS = 20_000 # PPO/DQN training steps (CPU-friendly)
NES_SAMPLES = 50      # NES batched — fast now
ZOO_SAMPLES = 50      # ZOO query-based
JSMA_SAMPLES = 50     # JSMA per-sample

def log(msg):
    print(msg)
    sys.stdout.flush()

# ── Load Data ───────────────────────────────────────────────
print("=" * 70)
print("  ADVERSIM IDS — FULL BENCHMARK")
print("=" * 70)

ds = NSLKDDDataset()
ds.load_and_preprocess()
print(f"\nDataset: NSL-KDD (KDDTrain+ 80/20 split)")
print(f"X_train: {ds.X_train.shape}  X_test: {ds.X_test.shape}")
print(f"Features: {ds.n_features}  Mutable: {ds.n_mutable}")

constraints = FeatureConstraints(mask=ds.feature_mask)

# Get attack samples from test set
attack_mask = ds.y_test == 1
X_all_attacks = ds.X_test[attack_mask]
print(f"Total attack samples in test: {len(X_all_attacks)}")

# Subsample
rng = np.random.RandomState(42)
idx = rng.choice(len(X_all_attacks), min(N_SAMPLES, len(X_all_attacks)), replace=False)
X_attacks = X_all_attacks[idx]
print(f"Using {len(X_attacks)} samples for evaluation")

# ── Load Models ─────────────────────────────────────────────
print("\n--- Loading Models ---")
rf = RandomForestIDS()
rf.load("models/saved/rf_nslkdd.pkl")
rf_det = rf.predict(X_attacks).mean()
print(f"RF detection rate on attack samples: {rf_det:.2%}")

mlp = MLPIDS(n_features=ds.n_features)
mlp.load("models/saved/mlp_nslkdd.pt")
mlp_det = mlp.predict(X_attacks).mean()
print(f"MLP detection rate on attack samples: {mlp_det:.2%}")

# ── Results Storage ─────────────────────────────────────────
results = []

def record(attack_name, model_name, X_orig, X_adv, model, other_model=None, elapsed=0):
    """Record metrics for one attack × model combination."""
    asr = attack_success_rate(model, X_adv)
    l2 = perturbation_distance(X_orig, X_adv, norm="l2")
    linf = perturbation_distance(X_orig, X_adv, norm="linf")

    row = {
        "attack": attack_name,
        "model": model_name,
        "asr": round(asr, 4),
        "l2_mean": round(l2, 6),
        "linf_mean": round(linf, 6),
        "n_samples": len(X_orig),
        "time_sec": round(elapsed, 1),
    }

    # Transferability
    if other_model is not None:
        ts = transferability_score(X_adv, other_model)
        row[f"transfer_{other_model.name}"] = round(ts, 4)

    # Top features
    top = feature_importance_shift(X_orig, X_adv, ds.feature_names)
    row["top_features"] = str([(f, round(v, 4)) for f, v in top[:5]])

    results.append(row)
    print(f"  ASR: {asr:.2%}  L2: {l2:.4f}  Linf: {linf:.4f}  Time: {elapsed:.1f}s")
    return asr


# ═══════════════════════════════════════════════════════════
# GRADIENT ATTACKS (MLP only — require ART PyTorchClassifier)
# ═══════════════════════════════════════════════════════════

# ── FGSM ────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  [1/7] FGSM -> MLP")
print("=" * 70)
from adversim.attacks.fgsm import FGSMAttack

t0 = time.time()
fgsm = FGSMAttack(mlp, constraints, eps=0.1)
X_adv_fgsm = fgsm.generate(X_attacks)
record("fgsm", "mlp", X_attacks, X_adv_fgsm, mlp, other_model=rf, elapsed=time.time()-t0)

# Also evaluate FGSM transferability to RF
asr_rf = attack_success_rate(rf, X_adv_fgsm)
print(f"  Transfer to RF: {asr_rf:.2%}")


# ── PGD ─────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  [2/7] PGD -> MLP")
print("=" * 70)
from adversim.attacks.pgd import PGDAttack

t0 = time.time()
pgd = PGDAttack(mlp, constraints, eps=0.1, eps_step=0.01, max_iter=100)
X_adv_pgd = pgd.generate(X_attacks)
record("pgd", "mlp", X_attacks, X_adv_pgd, mlp, other_model=rf, elapsed=time.time()-t0)


# ── JSMA ────────────────────────────────────────────────────
print("\n" + "=" * 70)
print(f"  [3/7] JSMA -> MLP  ({JSMA_SAMPLES} samples — slow per-sample)")
print("=" * 70)
from adversim.attacks.jsma import JSMAAttack

X_jsma_subset = X_attacks[:JSMA_SAMPLES]
t0 = time.time()
jsma = JSMAAttack(mlp, constraints, theta=0.1, gamma=1.0)
X_adv_jsma = jsma.generate(X_jsma_subset)
record("jsma", "mlp", X_jsma_subset, X_adv_jsma, mlp, other_model=rf, elapsed=time.time()-t0)


# ── ZOO ─────────────────────────────────────────────────────
print("\n" + "=" * 70)
print(f"  [4/7] ZOO -> MLP  ({ZOO_SAMPLES} samples — query-based, slow)")
print("=" * 70)
from adversim.attacks.zoo import ZOOAttack

X_zoo_subset = X_attacks[:ZOO_SAMPLES]
t0 = time.time()
zoo = ZOOAttack(mlp, constraints, confidence=0.5, max_iter=50, learning_rate=0.01)
X_adv_zoo = zoo.generate(X_zoo_subset)
record("zoo", "mlp", X_zoo_subset, X_adv_zoo, mlp, other_model=rf, elapsed=time.time()-t0)


# ═══════════════════════════════════════════════════════════
# BLACK-BOX ATTACKS (both RF and MLP)
# ═══════════════════════════════════════════════════════════

# ── NES -> MLP ──────────────────────────────────────────────
print("\n" + "=" * 70)
print(f"  [5a/7] NES -> MLP  ({NES_SAMPLES} samples)")
print("=" * 70)
from adversim.attacks.nes import NESAttack

X_nes_subset = X_attacks[:NES_SAMPLES]
t0 = time.time()
nes_mlp = NESAttack(mlp, constraints, sigma=0.01, lr=0.01, iterations=100, n_samples=50)
X_adv_nes_mlp = nes_mlp.generate(X_nes_subset)
record("nes", "mlp", X_nes_subset, X_adv_nes_mlp, mlp, other_model=rf, elapsed=time.time()-t0)

# ── NES -> RF ───────────────────────────────────────────────
print("\n" + "=" * 70)
print(f"  [5b/7] NES -> RF  ({NES_SAMPLES} samples)")
print("=" * 70)

t0 = time.time()
nes_rf = NESAttack(rf, constraints, sigma=0.01, lr=0.01, iterations=100, n_samples=50)
X_adv_nes_rf = nes_rf.generate(X_nes_subset)
record("nes", "rf", X_nes_subset, X_adv_nes_rf, rf, other_model=mlp, elapsed=time.time()-t0)


# ═══════════════════════════════════════════════════════════
# RL ATTACKS (both RF and MLP — requires training agents)
# ═══════════════════════════════════════════════════════════

# ── PPO -> RF ───────────────────────────────────────────────
print("\n" + "=" * 70)
print(f"  [6a/7] PPO -> RF  (training {RL_TIMESTEPS} steps)")
print("=" * 70)
from adversim.attacks.rl_agent import RLAttack

X_rl_subset = X_attacks[:NES_SAMPLES]  # Same size as NES for fair comparison

t0 = time.time()
ppo_rf = RLAttack(rf, constraints, dataset=ds, algorithm="ppo", total_timesteps=RL_TIMESTEPS)
ppo_rf.train()
X_adv_ppo_rf = ppo_rf.generate(X_rl_subset)
record("ppo", "rf", X_rl_subset, X_adv_ppo_rf, rf, other_model=mlp, elapsed=time.time()-t0)
ppo_rf.save_agent("models/saved/ppo_rf_nslkdd")

# ── PPO -> MLP ──────────────────────────────────────────────
print("\n" + "=" * 70)
print(f"  [6b/7] PPO -> MLP  (training {RL_TIMESTEPS} steps)")
print("=" * 70)

t0 = time.time()
ppo_mlp = RLAttack(mlp, constraints, dataset=ds, algorithm="ppo", total_timesteps=RL_TIMESTEPS)
ppo_mlp.train()
X_adv_ppo_mlp = ppo_mlp.generate(X_rl_subset)
record("ppo", "mlp", X_rl_subset, X_adv_ppo_mlp, mlp, other_model=rf, elapsed=time.time()-t0)
ppo_mlp.save_agent("models/saved/ppo_mlp_nslkdd")

# ── DQN -> RF ──────────────────────────────────────────────
print("\n" + "=" * 70)
print(f"  [7a/7] DQN -> RF  (training {RL_TIMESTEPS} steps)")
print("=" * 70)

t0 = time.time()
dqn_rf = RLAttack(rf, constraints, dataset=ds, algorithm="dqn", total_timesteps=RL_TIMESTEPS)
dqn_rf.train()
X_adv_dqn_rf = dqn_rf.generate(X_rl_subset)
record("dqn", "rf", X_rl_subset, X_adv_dqn_rf, rf, other_model=mlp, elapsed=time.time()-t0)

# ── DQN -> MLP ─────────────────────────────────────────────
print("\n" + "=" * 70)
print(f"  [7b/7] DQN -> MLP  (training {RL_TIMESTEPS} steps)")
print("=" * 70)

t0 = time.time()
dqn_mlp = RLAttack(mlp, constraints, dataset=ds, algorithm="dqn", total_timesteps=RL_TIMESTEPS)
dqn_mlp.train()
X_adv_dqn_mlp = dqn_mlp.generate(X_rl_subset)
record("dqn", "mlp", X_rl_subset, X_adv_dqn_mlp, mlp, other_model=rf, elapsed=time.time()-t0)


# ═══════════════════════════════════════════════════════════
# RESULTS SUMMARY
# ═══════════════════════════════════════════════════════════
print("\n\n" + "=" * 70)
print("  FULL BENCHMARK RESULTS")
print("=" * 70)

df = pd.DataFrame(results)

# Save
output_dir = Path("results")
output_dir.mkdir(exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
df.to_csv(output_dir / f"benchmark_{timestamp}.csv", index=False)
df.to_csv(output_dir / "benchmark_latest.csv", index=False)

# Display
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 120)
print(df[["attack", "model", "asr", "l2_mean", "linf_mean", "n_samples", "time_sec"]].to_string(index=False))

print("\n--- Key Findings ---")
best = df.loc[df["asr"].idxmax()]
print(f"Highest ASR: {best['attack']} -> {best['model']} at {best['asr']:.2%}")

gradient_attacks = df[df["attack"].isin(["fgsm", "pgd", "jsma"])]
rl_attacks = df[df["attack"].isin(["ppo", "dqn"])]

if len(gradient_attacks) > 0 and len(rl_attacks) > 0:
    grad_mean = gradient_attacks["asr"].mean()
    rl_mean = rl_attacks["asr"].mean()
    print(f"Mean gradient ASR: {grad_mean:.2%}")
    print(f"Mean RL ASR:       {rl_mean:.2%}")
    print(f"RL advantage:      {rl_mean - grad_mean:+.2%}")

# Generate plots
print("\n--- Generating Plots ---")
from adversim.evaluation.plots import generate_all_plots
generate_all_plots(df)

print(f"\nResults saved to results/benchmark_{timestamp}.csv")
print("Benchmark complete!")
