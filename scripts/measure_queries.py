"""M2: target-model query cost per attack (threat-model realism).

Counts how many inputs each attack submits to the target IDS to produce one
adversarial sample. A gated forward_pre_hook on the MLP sums input ROWS scored
(a "query" = one input evaluated), covering gradient evals, black-box probes,
and RL env steps alike.

Reported (target = MLP, NSL-KDD):
  - mean & median queries per sample
  - queries per SUCCESSFUL evasion (total queries / #evaded)
For PPO/DQN: training queries (env steps) + inference queries-to-evasion.
"""

import argparse
import statistics as st
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    N = args.n

    from adversim.data.nslkdd import NSLKDDDataset
    from adversim.models.mlp import MLPIDS
    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.attacks.fgsm import FGSMAttack
    from adversim.attacks.pgd import PGDAttack
    from adversim.attacks.jsma import JSMAAttack
    from adversim.attacks.zoo import ZOOAttack
    from adversim.attacks.nes import NESAttack

    ds = NSLKDDDataset(); ds.load_and_preprocess()
    mlp = MLPIDS(n_features=ds.n_features); mlp.load("models/saved/mlp_nslkdd.pt")
    c = FeatureConstraints(mask=ds.feature_mask)
    Xall = ds.X_test[ds.y_test == 1].astype(np.float32)
    idx = np.random.RandomState(42).choice(len(Xall), N, replace=False)
    X = Xall[idx]

    state = {"q": 0, "on": True}
    def hook(module, inp):
        if state["on"]:
            state["q"] += int(inp[0].shape[0])
    mlp.model.register_forward_pre_hook(hook)

    attacks = {
        "FGSM": FGSMAttack(mlp, c, eps=0.1),
        "PGD":  PGDAttack(mlp, c, eps=0.1, max_iter=100),
        "JSMA": JSMAAttack(mlp, c, theta=0.1, gamma=1.0),
        "ZOO":  ZOOAttack(mlp, c, max_iter=50, nb_parallel=1),
        "NES":  NESAttack(mlp, c, iterations=200, sigma=0.01),
    }

    print(f"target=MLP(NSL-KDD)  N={N} samples\n")
    print(f"{'attack':6s} {'mean q/samp':>11s} {'median':>7s} {'q/evasion':>10s} {'ASR':>6s}")
    for name, atk in attacks.items():
        per_q, evs = [], []
        for i in range(N):
            state["q"] = 0; state["on"] = True
            xadv = atk.generate(X[i:i+1])
            per_q.append(state["q"])
            state["on"] = False               # exclude the evasion check
            evs.append(int(mlp.predict(xadv.reshape(1, -1))[0] == 0))
        n_ev = sum(evs); total = sum(per_q)
        qpe = (total / n_ev) if n_ev else float("nan")
        print(f"{name:6s} {np.mean(per_q):11.1f} {st.median(per_q):7.0f} "
              f"{qpe:10.1f} {n_ev/N:6.1%}")

    # ---------- RL inference queries-to-evasion ----------
    from stable_baselines3 import PPO, DQN
    from adversim.gym_env.ids_gym import IDSGym
    state["on"] = False  # RL measured in env steps, not forward rows
    print("\n--- RL: training queries + inference queries-to-evasion ---")
    print(f"{'agent':6s} {'train queries':>13s} {'mean steps->evade':>17s} {'median':>7s} {'ASR':>6s}")
    for name, cls, path, tsteps in [
        ("PPO", PPO, "models/saved/ppo_mlp_nslkdd.zip", 150_000),
        ("DQN", DQN, "models/saved/dqn_mlp_nslkdd.zip", 50_000),
    ]:
        env = IDSGym(ids_model=mlp, dataset=ds, discrete=(name == "DQN"))
        agent = cls.load(path, env=env)
        steps_ev, evs = [], []
        for i in range(N):
            env.reset()
            env._current_obs = X[i].copy(); env._original_obs = X[i].copy()
            obs = X[i].copy(); done = False; steps = 0; info = {}
            while not done:
                action, _ = agent.predict(obs, deterministic=True)
                obs, _, term, trunc, info = env.step(action); steps += 1
                done = term or trunc
            evs.append(int(info.get("evaded", False)))
            if info.get("evaded", False):
                steps_ev.append(steps)
        n_ev = sum(evs)
        mean_s = np.mean(steps_ev) if steps_ev else float("nan")
        med_s = st.median(steps_ev) if steps_ev else float("nan")
        print(f"{name:6s} {tsteps:13,d} {mean_s:17.1f} {med_s:7.0f} {n_ev/N:6.1%}")


if __name__ == "__main__":
    main()
