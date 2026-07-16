import os
import sys
from pathlib import Path
import pandas as pd

from adversim.data.nslkdd import NSLKDDDataset
from adversim.gym_env.constraints import FeatureConstraints
from adversim.models.mlp import MLPIDS
from adversim.models.random_forest import RandomForestIDS
from adversim.evaluation.evaluator import Evaluator

# Import attacks
from adversim.attacks.fgsm import FGSMAttack
from adversim.attacks.pgd import PGDAttack
from adversim.attacks.jsma import JSMAAttack
from adversim.attacks.zoo import ZOOAttack
from adversim.attacks.nes import NESAttack
from adversim.attacks.rl_agent import RLAttack

def main():
    ds = NSLKDDDataset()
    ds.load_and_preprocess()
    constraints = FeatureConstraints(mask=ds.feature_mask)

    # Load models
    rf = RandomForestIDS()
    rf.load("models/saved/rf_nslkdd.pkl")
    
    mlp = MLPIDS(n_features=ds.n_features)
    mlp.load("models/saved/mlp_nslkdd.pt")

    n_samples = 100 # keep it small so it finishes fast
    attack_mask = ds.y_test == 1
    X_attacks = ds.X_test[attack_mask][:n_samples]

    results = []

    # 1. Evaluate MLP with gradient attacks + ZOO + NES + PPO
    print("Evaluating MLP...")
    fgsm_atk = FGSMAttack(mlp, constraints)
    pgd_atk = PGDAttack(mlp, constraints)
    jsma_atk = JSMAAttack(mlp, constraints)
    zoo_atk = ZOOAttack(mlp, constraints, max_iter=20)
    nes_atk = NESAttack(mlp, constraints, iterations=20)
    
    # Train RL agents briefly
    ppo_atk = RLAttack(mlp, constraints, ds, algorithm="ppo", total_timesteps=5000)
    ppo_atk.train()

    evaluator = Evaluator()
    df_mlp = evaluator.run_full_benchmark(
        attacks=[fgsm_atk, pgd_atk, jsma_atk, zoo_atk, nes_atk, ppo_atk],
        X_test_attacks=X_attacks,
        primary_model=mlp,
        feature_names=ds.feature_names,
        n_samples=n_samples,
    )
    df_mlp['Target_Model'] = 'MLP'
    results.append(df_mlp)

    # 2. Evaluate RF with black-box attacks
    print("Evaluating RF...")
    zoo_rf = ZOOAttack(rf, constraints, max_iter=20)
    nes_rf = NESAttack(rf, constraints, iterations=20)
    
    ppo_rf = RLAttack(rf, constraints, ds, algorithm="ppo", total_timesteps=5000)
    ppo_rf.train()

    df_rf = evaluator.run_full_benchmark(
        attacks=[zoo_rf, nes_rf, ppo_rf],
        X_test_attacks=X_attacks,
        primary_model=rf,
        feature_names=ds.feature_names,
        n_samples=n_samples,
    )
    df_rf['Target_Model'] = 'RF'
    results.append(df_rf)

    final_df = pd.concat(results, ignore_index=True)
    print("\nFINAL RESULTS TABLE:")
    print(final_df[['Target_Model', 'Attack', 'ASR', 'Avg_L2', 'Avg_Linf']].to_markdown())

if __name__ == "__main__":
    main()
