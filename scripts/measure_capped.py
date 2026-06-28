"""M2 (optional-but-strong): does the RL advantage survive a realistic query budget?

Retrains PPO/DQN on the MLP IDS under hard training-query caps (= env steps =
target queries) and reports ASR at each cap. Answers the board's objection that
150k training queries is unrealistic for a black-box attacker.
"""

import argparse
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from adversim.data.nslkdd import NSLKDDDataset
    from adversim.models.mlp import MLPIDS
    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.attacks.rl_agent import RLAttack
    from adversim.evaluation.metrics import attack_success_rate

    ds = NSLKDDDataset(); ds.load_and_preprocess()
    mlp = MLPIDS(n_features=ds.n_features); mlp.load("models/saved/mlp_nslkdd.pt")
    c = FeatureConstraints(mask=ds.feature_mask)
    Xall = ds.X_test[ds.y_test == 1].astype(np.float32)
    idx = np.random.RandomState(42).choice(len(Xall), args.n, replace=False)
    X = Xall[idx]

    caps = {
        "ppo": [100, 1_000, 10_000, 50_000, 150_000],
        "dqn": [100, 1_000, 10_000, 50_000],
    }
    print(f"target=MLP(NSL-KDD)  N={args.n} eval samples  seed={args.seed}\n")
    print(f"{'algo':4s} {'train queries':>13s} {'ASR':>7s}")
    for algo, budgets in caps.items():
        for cap in budgets:
            np.random.seed(args.seed); torch.manual_seed(args.seed)
            atk = RLAttack(mlp, c, dataset=ds, algorithm=algo, total_timesteps=cap)
            atk.train(total_timesteps=cap, seed=args.seed)
            asr = attack_success_rate(mlp, atk.generate(X))
            print(f"{algo.upper():4s} {cap:13,d} {asr:7.1%}", flush=True)


if __name__ == "__main__":
    main()
