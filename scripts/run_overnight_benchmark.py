"""Overnight full benchmark — run all 7 attacks x 2 models on NSL-KDD.

Usage: python scripts/run_overnight_benchmark.py
Expected runtime: 2-4 hours
"""

import time
import numpy as np
import pandas as pd
from datetime import datetime

from adversim.data.nslkdd import NSLKDDDataset
from adversim.gym_env.constraints import FeatureConstraints
from adversim.models.mlp import MLPIDS
from adversim.models.random_forest import RandomForestIDS
from adversim.evaluation.evaluator import Evaluator

from adversim.attacks.fgsm import FGSMAttack
from adversim.attacks.pgd import PGDAttack
from adversim.attacks.jsma import JSMAAttack
from adversim.attacks.zoo import ZOOAttack
from adversim.attacks.nes import NESAttack
from adversim.attacks.rl_agent import RLAttack


N_SAMPLES = 1000
PPO_TIMESTEPS = 150_000
DQN_TIMESTEPS = 150_000


def main():
    start_time = time.time()
    print(f"{'='*70}")
    print(f"  ADVERSIM IDS — FULL OVERNIGHT BENCHMARK")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Samples: {N_SAMPLES} | PPO steps: {PPO_TIMESTEPS} | DQN steps: {DQN_TIMESTEPS}")
    print(f"{'='*70}\n")

    # Load dataset
    ds = NSLKDDDataset()
    ds.load_and_preprocess()
    constraints = FeatureConstraints(mask=ds.feature_mask)

    # Load models
    rf = RandomForestIDS()
    rf.load("models/saved/rf_nslkdd.pkl")

    mlp = MLPIDS(n_features=ds.n_features)
    mlp.load("models/saved/mlp_nslkdd.pt")

    # Get attack samples
    attack_mask = ds.y_test == 1
    X_attacks = ds.X_test[attack_mask]

    evaluator = Evaluator()
    all_results = []

    # ================================================================
    # PHASE 1: MLP — White-box attacks (FGSM, PGD, JSMA)
    # ================================================================
    print(f"\n{'#'*70}")
    print(f"  PHASE 1: MLP — White-box gradient attacks")
    print(f"{'#'*70}")

    fgsm = FGSMAttack(mlp, constraints, eps=0.1)
    pgd = PGDAttack(mlp, constraints, eps=0.1, max_iter=100)
    jsma = JSMAAttack(mlp, constraints, theta=0.1, gamma=1.0)

    df_mlp_wb = evaluator.run_full_benchmark(
        attacks=[fgsm, pgd, jsma],
        X_test_attacks=X_attacks,
        primary_model=mlp,
        transfer_models=[rf],
        feature_names=ds.feature_names,
        n_samples=N_SAMPLES,
    )
    df_mlp_wb["target_model"] = "MLP"
    df_mlp_wb["attack_type"] = "white-box"
    all_results.append(df_mlp_wb)

    elapsed = time.time() - start_time
    print(f"\n  Phase 1 done ({elapsed/60:.1f} min elapsed)")

    # ================================================================
    # PHASE 2: MLP — Black-box attacks (ZOO, NES)
    # ================================================================
    print(f"\n{'#'*70}")
    print(f"  PHASE 2: MLP — Black-box query attacks")
    print(f"{'#'*70}")

    zoo_mlp = ZOOAttack(mlp, constraints, max_iter=200, nb_parallel=5)
    nes_mlp = NESAttack(mlp, constraints, iterations=200, sigma=0.01)

    df_mlp_bb = evaluator.run_full_benchmark(
        attacks=[zoo_mlp, nes_mlp],
        X_test_attacks=X_attacks,
        primary_model=mlp,
        transfer_models=[rf],
        feature_names=ds.feature_names,
        n_samples=N_SAMPLES,
    )
    df_mlp_bb["target_model"] = "MLP"
    df_mlp_bb["attack_type"] = "black-box"
    all_results.append(df_mlp_bb)

    elapsed = time.time() - start_time
    print(f"\n  Phase 2 done ({elapsed/60:.1f} min elapsed)")

    # ================================================================
    # PHASE 3: MLP — RL attacks (PPO, DQN)
    # ================================================================
    print(f"\n{'#'*70}")
    print(f"  PHASE 3: MLP — RL-based attacks (PPO + DQN)")
    print(f"{'#'*70}")

    ppo_mlp = RLAttack(mlp, constraints, ds, algorithm="ppo", total_timesteps=PPO_TIMESTEPS)
    print(f"\n  Training PPO on MLP ({PPO_TIMESTEPS} timesteps)...")
    ppo_mlp.train()
    ppo_mlp.save_agent("models/saved/ppo_mlp_nslkdd")

    dqn_mlp = RLAttack(mlp, constraints, ds, algorithm="dqn", total_timesteps=DQN_TIMESTEPS)
    print(f"\n  Training DQN on MLP ({DQN_TIMESTEPS} timesteps)...")
    dqn_mlp.train()
    dqn_mlp.save_agent("models/saved/dqn_mlp_nslkdd")

    df_mlp_rl = evaluator.run_full_benchmark(
        attacks=[ppo_mlp, dqn_mlp],
        X_test_attacks=X_attacks,
        primary_model=mlp,
        transfer_models=[rf],
        feature_names=ds.feature_names,
        n_samples=N_SAMPLES,
    )
    df_mlp_rl["target_model"] = "MLP"
    df_mlp_rl["attack_type"] = "rl-based"
    all_results.append(df_mlp_rl)

    elapsed = time.time() - start_time
    print(f"\n  Phase 3 done ({elapsed/60:.1f} min elapsed)")

    # ================================================================
    # PHASE 4: RF — Black-box attacks (ZOO, NES)
    # ================================================================
    print(f"\n{'#'*70}")
    print(f"  PHASE 4: RF — Black-box query attacks")
    print(f"{'#'*70}")

    zoo_rf = ZOOAttack(rf, constraints, max_iter=200, nb_parallel=5)
    nes_rf = NESAttack(rf, constraints, iterations=200, sigma=0.01)

    df_rf_bb = evaluator.run_full_benchmark(
        attacks=[zoo_rf, nes_rf],
        X_test_attacks=X_attacks,
        primary_model=rf,
        transfer_models=[mlp],
        feature_names=ds.feature_names,
        n_samples=N_SAMPLES,
    )
    df_rf_bb["target_model"] = "RF"
    df_rf_bb["attack_type"] = "black-box"
    all_results.append(df_rf_bb)

    elapsed = time.time() - start_time
    print(f"\n  Phase 4 done ({elapsed/60:.1f} min elapsed)")

    # ================================================================
    # PHASE 5: RF — RL attacks (PPO, DQN)
    # ================================================================
    print(f"\n{'#'*70}")
    print(f"  PHASE 5: RF — RL-based attacks (PPO + DQN)")
    print(f"{'#'*70}")

    ppo_rf = RLAttack(rf, constraints, ds, algorithm="ppo", total_timesteps=PPO_TIMESTEPS)
    print(f"\n  Training PPO on RF ({PPO_TIMESTEPS} timesteps)...")
    ppo_rf.train()
    ppo_rf.save_agent("models/saved/ppo_rf_nslkdd")

    dqn_rf = RLAttack(rf, constraints, ds, algorithm="dqn", total_timesteps=DQN_TIMESTEPS)
    print(f"\n  Training DQN on RF ({DQN_TIMESTEPS} timesteps)...")
    dqn_rf.train()
    dqn_rf.save_agent("models/saved/dqn_rf_nslkdd")

    df_rf_rl = evaluator.run_full_benchmark(
        attacks=[ppo_rf, dqn_rf],
        X_test_attacks=X_attacks,
        primary_model=rf,
        transfer_models=[mlp],
        feature_names=ds.feature_names,
        n_samples=N_SAMPLES,
    )
    df_rf_rl["target_model"] = "RF"
    df_rf_rl["attack_type"] = "rl-based"
    all_results.append(df_rf_rl)

    # ================================================================
    # COMBINE + SAVE FINAL RESULTS
    # ================================================================
    final_df = pd.concat(all_results, ignore_index=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_path = f"results/full_benchmark_{timestamp}.csv"
    final_df.to_csv(final_path, index=False)
    final_df.to_csv("results/full_benchmark_latest.csv", index=False)

    total_time = time.time() - start_time

    print(f"\n\n{'='*70}")
    print(f"  BENCHMARK COMPLETE")
    print(f"  Total time: {total_time/60:.1f} min ({total_time/3600:.1f} hrs)")
    print(f"  Results: {final_path}")
    print(f"{'='*70}\n")

    # Print final summary table
    cols = ["target_model", "attack_type", "attack", "asr", "l2_mean", "linf_mean"]
    transfer_cols = [c for c in final_df.columns if c.startswith("transfer_")]
    print(final_df[cols + transfer_cols].to_string(index=False))

    # Generate plots
    from adversim.evaluation.plots import generate_all_plots
    generate_all_plots(final_df)
    print("\nPlots saved to results/plots/")


if __name__ == "__main__":
    main()
