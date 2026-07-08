"""Transferability against the PINNED MLP checkpoint (+ existing RF).

Craft adversarial examples on one model (source), evaluate the SAME examples on
the other (target). No IDS retraining -- MLP and RF are loaded from disk; RL
agents are trained against the loaded source model exactly as in Table 5.

  MLP -> RF for all 7 attacks (FGSM, PGD, JSMA, ZOO, NES, PPO, DQN)
  RF  -> MLP for PPO (released RF-PPO agent; RF is unchanged)

Stochastic cells (ZOO, NES, PPO, DQN) use the same seeds as Table 5 (0..4);
deterministic cells (FGSM, PGD, JSMA) are single-run.

Incremental + resumable: each cell is appended to results/transfer_pinned.csv
as it completes and skipped on restart.  `--report` just prints the table.
"""

import argparse
import random
from pathlib import Path
import numpy as np
import pandas as pd

CSV = Path("results/transfer_pinned.csv")


def set_all_seeds(s):
    random.seed(s); np.random.seed(s)
    import torch; torch.manual_seed(s)


def done_cells():
    if not CSV.exists():
        return set()
    d = pd.read_csv(CSV)
    return set(zip(d["attack"], d["dir"], d["seed"].astype(str)))


def append(attack, direction, seed, s, t):
    row = pd.DataFrame([{"attack": attack, "dir": direction, "seed": seed,
                         "source_asr": round(s, 4), "target_asr": round(t, 4)}])
    row.to_csv(CSV, mode="a", header=not CSV.exists(), index=False)


def report():
    df = pd.read_csv(CSV)
    df["seed"] = df["seed"].astype(str)
    def agg(name, direction):
        g = df[(df.attack == name) & (df["dir"] == direction)]
        return g.source_asr.mean(), g.target_asr.mean(), len(g)
    order = [("fgsm", "MLP->RF"), ("pgd", "MLP->RF"), ("jsma", "MLP->RF"),
             ("zoo", "MLP->RF"), ("nes", "MLP->RF"), ("ppo", "MLP->RF"),
             ("dqn", "MLP->RF"), ("ppo", "RF->MLP")]
    stoch = {"zoo", "nes", "ppo", "dqn"}
    print(f"\n{'Attack (S->T)':18s}{'source_ASR':>11s}{'target_ASR':>12s}{'transfer_rate':>15s}")
    for name, d in order:
        s, t, n = agg(name, d)
        if n == 0:
            print(f"{name.upper()+' ('+d+')':18s}{'pending':>11s}")
            continue
        rate = (t / s * 100) if s > 0 else float("nan")
        star = "*" if (name in stoch and d == "MLP->RF") else ""
        print(f"{name.upper()+' ('+d.replace('->','→')+')':18s}{s*100:10.1f}%{t*100:11.1f}%{rate:14.1f}%{star}")
    print("* stochastic: mean over seeds 0-4  (RF→MLP PPO uses the released RF agent)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        report(); return

    from adversim.data.nslkdd import NSLKDDDataset
    from adversim.models.mlp import MLPIDS
    from adversim.models.random_forest import RandomForestIDS
    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.evaluation.metrics import attack_success_rate
    from adversim.attacks.fgsm import FGSMAttack
    from adversim.attacks.pgd import PGDAttack
    from adversim.attacks.jsma import JSMAAttack
    from adversim.attacks.zoo import ZOOAttack
    from adversim.attacks.nes import NESAttack
    from adversim.attacks.rl_agent import RLAttack

    ds = NSLKDDDataset(); ds.load_and_preprocess()
    mlp = MLPIDS(n_features=ds.n_features); mlp.load("models/saved/mlp_nslkdd.pt")
    rf = RandomForestIDS(); rf.load("models/saved/rf_nslkdd.pkl"); rf.model.n_jobs = 1
    c = FeatureConstraints(mask=ds.feature_mask)
    Xall = ds.X_test[ds.y_test == 1].astype(np.float32)
    X = Xall[np.random.RandomState(42).choice(len(Xall), 1000, replace=False)]
    seeds = [0, 1, 2, 3, 4]
    done = done_cells()

    def craft_mlp(name, seed):
        set_all_seeds(seed if isinstance(seed, int) else 0)
        if name == "fgsm": a = FGSMAttack(mlp, c, eps=0.1)
        elif name == "pgd": a = PGDAttack(mlp, c, eps=0.1, max_iter=100)
        elif name == "jsma": a = JSMAAttack(mlp, c, theta=0.1, gamma=1.0)
        elif name == "zoo": a = ZOOAttack(mlp, c, max_iter=50, nb_parallel=1)
        elif name == "nes": a = NESAttack(mlp, c, iterations=200, sigma=0.01)
        else:
            steps = 150_000 if name == "ppo" else 50_000
            a = RLAttack(mlp, c, dataset=ds, algorithm=name, total_timesteps=steps)
            a.train(total_timesteps=steps, seed=seed)
        Xadv = a.generate(X)
        return attack_success_rate(mlp, Xadv), attack_success_rate(rf, Xadv)

    plan = [("fgsm", "det"), ("pgd", "det"), ("jsma", "det")] + \
           [(n, sd) for n in ("zoo", "nes", "ppo", "dqn") for sd in seeds]
    for name, seed in plan:
        if (name, "MLP->RF", str(seed)) in done:
            print(f"skip {name} seed={seed} (done)", flush=True); continue
        s, t = craft_mlp(name, seed)
        append(name, "MLP->RF", seed, s, t)
        print(f"{name} MLP->RF seed={seed}  src={s:.3f} tgt={t:.3f}", flush=True)

    if ("ppo", "RF->MLP", "released") not in done:
        rf_ppo = RLAttack(rf, c, dataset=ds, algorithm="ppo",
                          model_path="models/saved/ppo_rf_nslkdd.zip")
        Xadv = rf_ppo.generate(X)
        s = attack_success_rate(rf, Xadv); t = attack_success_rate(mlp, Xadv)
        append("ppo", "RF->MLP", "released", s, t)
        print(f"ppo RF->MLP released  src={s:.3f} tgt={t:.3f}", flush=True)

    report()


if __name__ == "__main__":
    main()
