"""Transferability Analysis + CICIDS2017 Generalization.

Two experiments that strengthen the paper:
1. Transferability matrix — do attacks trained on MLP fool RF? Vice versa?
2. CICIDS2017 benchmark — do results generalize beyond NSL-KDD?

Usage: python scripts/run_extra_experiments.py
"""

import time
import numpy as np
import pandas as pd
from datetime import datetime

from adversim.data.nslkdd import NSLKDDDataset
from adversim.gym_env.constraints import FeatureConstraints
from adversim.models.mlp import MLPIDS
from adversim.models.random_forest import RandomForestIDS
from adversim.evaluation.metrics import attack_success_rate, perturbation_distance

from adversim.attacks.fgsm import FGSMAttack
from adversim.attacks.pgd import PGDAttack
from adversim.attacks.jsma import JSMAAttack
from adversim.attacks.zoo import ZOOAttack
from adversim.attacks.nes import NESAttack
from adversim.attacks.rl_agent import RLAttack


N_SAMPLES = 500  # Smaller for speed — still statistically meaningful


def run_transferability():
    """Generate transferability matrix: train on model A, test on model B."""
    print(f"\n{'#'*70}")
    print(f"  EXPERIMENT 1: TRANSFERABILITY ANALYSIS")
    print(f"{'#'*70}\n")

    ds = NSLKDDDataset()
    ds.load_and_preprocess()
    constraints = FeatureConstraints(mask=ds.feature_mask)

    rf = RandomForestIDS()
    rf.load("models/saved/rf_nslkdd.pkl")
    mlp = MLPIDS(n_features=ds.n_features)
    mlp.load("models/saved/mlp_nslkdd.pt")

    attack_mask = ds.y_test == 1
    X_attacks = ds.X_test[attack_mask]
    idx = np.random.RandomState(42).choice(len(X_attacks), N_SAMPLES, replace=False)
    X = X_attacks[idx]

    results = []

    # --- Attacks crafted against MLP ---
    print(">>> Crafting attacks against MLP...")
    mlp_attacks = {
        "fgsm": FGSMAttack(mlp, constraints, eps=0.1),
        "pgd": PGDAttack(mlp, constraints, eps=0.1, max_iter=100),
        "jsma": JSMAAttack(mlp, constraints, theta=0.1, gamma=1.0),
        "zoo": ZOOAttack(mlp, constraints, max_iter=200, nb_parallel=5),
        "nes": NESAttack(mlp, constraints, iterations=200, sigma=0.01),
    }

    # Load pre-trained RL agents
    ppo_mlp = RLAttack(mlp, constraints, ds, algorithm="ppo",
                       model_path="models/saved/ppo_mlp_nslkdd.zip")
    dqn_mlp = RLAttack(mlp, constraints, ds, algorithm="dqn",
                       model_path="models/saved/dqn_mlp_nslkdd.zip")
    mlp_attacks["rl_ppo"] = ppo_mlp
    mlp_attacks["rl_dqn"] = dqn_mlp

    for name, attack in mlp_attacks.items():
        print(f"  Generating {name} adversarial examples...")
        X_adv = attack.generate(X)

        asr_mlp = attack_success_rate(mlp, X_adv)
        asr_rf = attack_success_rate(rf, X_adv)
        l2 = perturbation_distance(X, X_adv, norm="l2")

        results.append({
            "source_model": "MLP",
            "attack": name,
            "asr_on_mlp": round(asr_mlp, 4),
            "asr_on_rf": round(asr_rf, 4),
            "l2_mean": round(l2, 6),
        })
        print(f"    ASR on MLP: {asr_mlp:.1%} | ASR on RF: {asr_rf:.1%} | L2: {l2:.4f}")

    # --- Attacks crafted against RF (black-box + RL only) ---
    print("\n>>> Crafting attacks against RF...")
    rf_attacks = {
        "zoo": ZOOAttack(rf, constraints, max_iter=200, nb_parallel=5),
        "nes": NESAttack(rf, constraints, iterations=200, sigma=0.01),
    }

    # Load pre-trained RL agents for RF
    ppo_rf = RLAttack(rf, constraints, ds, algorithm="ppo",
                      model_path="models/saved/ppo_rf_nslkdd.zip")
    dqn_rf = RLAttack(rf, constraints, ds, algorithm="dqn",
                      model_path="models/saved/dqn_rf_nslkdd.zip")
    rf_attacks["rl_ppo"] = ppo_rf
    rf_attacks["rl_dqn"] = dqn_rf

    for name, attack in rf_attacks.items():
        print(f"  Generating {name} adversarial examples...")
        X_adv = attack.generate(X)

        asr_mlp = attack_success_rate(mlp, X_adv)
        asr_rf = attack_success_rate(rf, X_adv)
        l2 = perturbation_distance(X, X_adv, norm="l2")

        results.append({
            "source_model": "RF",
            "attack": name,
            "asr_on_mlp": round(asr_mlp, 4),
            "asr_on_rf": round(asr_rf, 4),
            "l2_mean": round(l2, 6),
        })
        print(f"    ASR on MLP: {asr_mlp:.1%} | ASR on RF: {asr_rf:.1%} | L2: {l2:.4f}")

    df = pd.DataFrame(results)
    df.to_csv("results/transferability_matrix.csv", index=False)
    print(f"\n{'='*60}")
    print("TRANSFERABILITY MATRIX:")
    print(df.to_string(index=False))
    print(f"\nSaved to results/transferability_matrix.csv")
    return df


def run_cicids2017():
    """Run key attacks on CICIDS2017 to show generalization."""
    print(f"\n{'#'*70}")
    print(f"  EXPERIMENT 2: CICIDS2017 GENERALIZATION")
    print(f"{'#'*70}\n")

    from adversim.data.cicids2017 import CICIDS2017Dataset

    ds = CICIDS2017Dataset()
    print("Loading CICIDS2017 dataset...")
    ds.load_and_preprocess()
    print(f"  Features: {ds.n_features}, Mutable: {ds.n_mutable}")
    print(f"  Train: {ds.X_train.shape}, Test: {ds.X_test.shape}")
    print(f"  Attack ratio: {ds.y_test.mean():.2%}")

    constraints = FeatureConstraints(mask=ds.feature_mask)

    # Train MLP on CICIDS2017
    print("\nTraining MLP on CICIDS2017...")
    mlp = MLPIDS(n_features=ds.n_features)
    mlp.fit(ds.X_train, ds.y_train)
    eval_result = mlp.evaluate(ds.X_test, ds.y_test)
    print(f"  MLP accuracy: {eval_result['accuracy']:.2%}")
    mlp.save("models/saved/mlp_cicids2017.pt")

    # Train RF on CICIDS2017
    print("Training RF on CICIDS2017...")
    rf = RandomForestIDS()
    rf.fit(ds.X_train, ds.y_train)
    eval_result = rf.evaluate(ds.X_test, ds.y_test)
    print(f"  RF accuracy: {eval_result['accuracy']:.2%}")
    rf.save("models/saved/rf_cicids2017.pkl")

    # Get attack samples
    attack_mask = ds.y_test == 1
    X_attacks = ds.X_test[attack_mask]
    n = min(N_SAMPLES, len(X_attacks))
    idx = np.random.RandomState(42).choice(len(X_attacks), n, replace=False)
    X = X_attacks[idx]
    print(f"\nUsing {n} attack samples for evaluation")

    results = []

    # Run 3 key attacks on MLP: FGSM, JSMA, PPO
    print("\n--- MLP attacks ---")

    print("  Running FGSM...")
    fgsm = FGSMAttack(mlp, constraints, eps=0.1)
    X_adv = fgsm.generate(X)
    asr = attack_success_rate(mlp, X_adv)
    l2 = perturbation_distance(X, X_adv, norm="l2")
    results.append({"dataset": "CICIDS2017", "model": "MLP", "attack": "fgsm", "asr": round(asr, 4), "l2_mean": round(l2, 6)})
    print(f"    FGSM: ASR={asr:.1%}, L2={l2:.4f}")

    print("  Running JSMA...")
    jsma = JSMAAttack(mlp, constraints, theta=0.1, gamma=1.0)
    X_adv = jsma.generate(X)
    asr = attack_success_rate(mlp, X_adv)
    l2 = perturbation_distance(X, X_adv, norm="l2")
    results.append({"dataset": "CICIDS2017", "model": "MLP", "attack": "jsma", "asr": round(asr, 4), "l2_mean": round(l2, 6)})
    print(f"    JSMA: ASR={asr:.1%}, L2={l2:.4f}")

    print("  Training PPO (50k steps)...")
    ppo = RLAttack(mlp, constraints, ds, algorithm="ppo", total_timesteps=50000)
    ppo.train()
    X_adv = ppo.generate(X)
    asr = attack_success_rate(mlp, X_adv)
    l2 = perturbation_distance(X, X_adv, norm="l2")
    results.append({"dataset": "CICIDS2017", "model": "MLP", "attack": "rl_ppo", "asr": round(asr, 4), "l2_mean": round(l2, 6)})
    print(f"    PPO: ASR={asr:.1%}, L2={l2:.4f}")

    # Run 2 key attacks on RF: NES, PPO
    print("\n--- RF attacks ---")

    print("  Running NES...")
    nes = NESAttack(rf, constraints, iterations=200, sigma=0.01)
    X_adv = nes.generate(X)
    asr = attack_success_rate(rf, X_adv)
    l2 = perturbation_distance(X, X_adv, norm="l2")
    results.append({"dataset": "CICIDS2017", "model": "RF", "attack": "nes", "asr": round(asr, 4), "l2_mean": round(l2, 6)})
    print(f"    NES: ASR={asr:.1%}, L2={l2:.4f}")

    print("  Training PPO on RF (50k steps)...")
    ppo_rf = RLAttack(rf, constraints, ds, algorithm="ppo", total_timesteps=50000)
    ppo_rf.train()
    X_adv = ppo_rf.generate(X)
    asr = attack_success_rate(rf, X_adv)
    l2 = perturbation_distance(X, X_adv, norm="l2")
    results.append({"dataset": "CICIDS2017", "model": "RF", "attack": "rl_ppo", "asr": round(asr, 4), "l2_mean": round(l2, 6)})
    print(f"    PPO: ASR={asr:.1%}, L2={l2:.4f}")

    df = pd.DataFrame(results)
    df.to_csv("results/cicids2017_benchmark.csv", index=False)
    print(f"\n{'='*60}")
    print("CICIDS2017 RESULTS:")
    print(df.to_string(index=False))
    print(f"\nSaved to results/cicids2017_benchmark.csv")
    return df


if __name__ == "__main__":
    start = time.time()
    print(f"{'='*70}")
    print(f"  ADVERSIM — ADDITIONAL EXPERIMENTS")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}")

    # Experiment 1: Transferability
    df_transfer = run_transferability()

    # Experiment 2: CICIDS2017
    try:
        df_cicids = run_cicids2017()
    except FileNotFoundError as e:
        print(f"\n  CICIDS2017 SKIPPED: {e}")
        print("  Place CICIDS2017 CSVs in Datasets/archive (1)/")
        df_cicids = None

    elapsed = time.time() - start
    print(f"\n{'='*70}")
    print(f"  ALL EXPERIMENTS COMPLETE")
    print(f"  Total time: {elapsed/60:.1f} min")
    print(f"{'='*70}")
