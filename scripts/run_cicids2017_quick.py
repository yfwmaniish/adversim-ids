"""CICIDS2017 quick benchmark — FGSM, PGD, JSMA only.

Fast generalization test (~15 min). No ZOO/RL to avoid hour-long waits.
Proves results generalize beyond NSL-KDD.

Usage: python scripts/run_cicids2017_quick.py
"""

import time
import numpy as np
import pandas as pd
from datetime import datetime

from adversim.data.cicids2017 import CICIDS2017Dataset
from adversim.gym_env.constraints import FeatureConstraints
from adversim.models.mlp import MLPIDS
from adversim.models.random_forest import RandomForestIDS
from adversim.evaluation.metrics import attack_success_rate, perturbation_distance
from adversim.attacks.fgsm import FGSMAttack
from adversim.attacks.pgd import PGDAttack
from adversim.attacks.jsma import JSMAAttack
from adversim.attacks.nes import NESAttack

N_SAMPLES = 500

print("=" * 60)
print("  CICIDS2017 GENERALIZATION BENCHMARK")
print(f"  Started: {datetime.now().strftime('%H:%M:%S')}")
print("=" * 60)

# Load dataset
print("\nLoading CICIDS2017...")
ds = CICIDS2017Dataset()
ds.load_and_preprocess()
print(f"  Features: {ds.n_features}, Mutable: {ds.n_mutable}")
print(f"  Train: {ds.X_train.shape}, Test: {ds.X_test.shape}")
print(f"  Attack ratio: {ds.y_test.mean():.2%}")

constraints = FeatureConstraints(mask=ds.feature_mask)

# Train MLP
print("\nTraining MLP on CICIDS2017...")
mlp = MLPIDS(n_features=ds.n_features)
mlp.fit(ds.X_train, ds.y_train)
acc = mlp.evaluate(ds.X_test, ds.y_test)["accuracy"]
print(f"  MLP accuracy: {acc:.2%}")
mlp.save("models/saved/mlp_cicids2017.pt")

# Train RF
print("Training RF on CICIDS2017...")
rf = RandomForestIDS()
rf.fit(ds.X_train, ds.y_train)
acc_rf = rf.evaluate(ds.X_test, ds.y_test)["accuracy"]
print(f"  RF accuracy: {acc_rf:.2%}")
rf.save("models/saved/rf_cicids2017.pkl")

# Sample attack data
X_attacks = ds.X_test[ds.y_test == 1]
n = min(N_SAMPLES, len(X_attacks))
idx = np.random.RandomState(42).choice(len(X_attacks), n, replace=False)
X = X_attacks[idx]
print(f"\nUsing {n} attack samples")

results = []

# MLP attacks
print("\n--- MLP attacks ---")
attacks_mlp = [
    ("fgsm", FGSMAttack(mlp, constraints, eps=0.1)),
    ("pgd", PGDAttack(mlp, constraints, eps=0.1, max_iter=100)),
    ("jsma", JSMAAttack(mlp, constraints, theta=0.1, gamma=1.0)),
    ("nes", NESAttack(mlp, constraints, iterations=200, sigma=0.01)),
]

for name, attack in attacks_mlp:
    t0 = time.time()
    print(f"  Running {name}...", end=" ", flush=True)
    X_adv = attack.generate(X)
    asr = attack_success_rate(mlp, X_adv)
    l2 = perturbation_distance(X, X_adv, norm="l2")
    elapsed = time.time() - t0
    print(f"ASR={asr:.1%}, L2={l2:.4f} ({elapsed:.0f}s)")
    results.append({
        "dataset": "CICIDS2017", "model": "MLP",
        "attack": name, "asr": round(asr, 4), "l2_mean": round(l2, 6),
    })

# RF attacks (FGSM/PGD skip since RF has no gradient; do NES only)
print("\n--- RF attacks ---")
attacks_rf = [
    ("nes", NESAttack(rf, constraints, iterations=200, sigma=0.01)),
]

for name, attack in attacks_rf:
    t0 = time.time()
    print(f"  Running {name}...", end=" ", flush=True)
    X_adv = attack.generate(X)
    asr = attack_success_rate(rf, X_adv)
    l2 = perturbation_distance(X, X_adv, norm="l2")
    elapsed = time.time() - t0
    print(f"ASR={asr:.1%}, L2={l2:.4f} ({elapsed:.0f}s)")
    results.append({
        "dataset": "CICIDS2017", "model": "RF",
        "attack": name, "asr": round(asr, 4), "l2_mean": round(l2, 6),
    })

df = pd.DataFrame(results)
df.to_csv("results/cicids2017_benchmark.csv", index=False)

print("\n" + "=" * 60)
print("CICIDS2017 RESULTS:")
print(df.to_string(index=False))
print(f"\nSaved to results/cicids2017_benchmark.csv")
print(f"Finished: {datetime.now().strftime('%H:%M:%S')}")
