"""Part 1 -- query-budget characterisation of PPO against MLP.

Rerun of the existing RL-attack procedure (adversim/attacks/rl_agent.py,
unmodified) with the training budget (total_timesteps) swept instead of
held fixed at 150,000. Same QueryCountingModel wrapper as
scripts/run_attack_suite.py -- wraps the model for BOTH the
training rollout collection (RLAttack.train(), via the IDSGym env it
builds internally) and the final generate() evaluation rollout, so
`queries_total` reflects every query issued across the attack's full
lifecycle, not just the nominal training budget passed in.

Budgets: 500, 1000, 2500, 5000, 10000, 25000, 50000, 100000, 150000.
Target: NSL-KDD MLP, both protocols. 5 seeds per budget point (RL seed
variance in this project has been high -- single-run points are not
usable).

Resumable: writes one row per (split, budget, seed) to
results/query_budget_raw.csv; skips rows already recorded with status=ok.

Does not modify any attack implementation, tier definition, or the
constraint mask.
"""
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

BUDGETS = [500, 1000, 2500, 5000, 10000, 25000, 50000, 100000, 150000]
SEEDS = list(range(5))
SPLITS = ["random", "official"]
N_SAMPLES = 1000
OUT = Path("results/query_budget_raw.csv")


def set_all_seeds(s: int) -> None:
    import random
    import torch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


class QueryCountingModel:
    """Verbatim wrapper from scripts/run_attack_suite.py -- counts every
    row scored via predict/predict_proba, whether during RL training
    (through the IDSGym env this wraps) or the final generate() rollout."""
    def __init__(self, model):
        self.model = model
        self.n_queries = 0

    def predict(self, X):
        self.n_queries += len(X)
        return self.model.predict(X)

    def predict_proba(self, X):
        self.n_queries += len(X)
        return self.model.predict_proba(X)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", default=",".join(str(b) for b in BUDGETS))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--splits", default=",".join(SPLITS))
    args = ap.parse_args()
    budgets = [int(b) for b in args.budgets.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    splits = [s for s in args.splits.split(",") if s]

    from adversim.data.nslkdd import NSLKDDDataset
    from adversim.data.registry import model_path
    from adversim.models.mlp import MLPIDS
    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.attacks.rl_agent import RLAttack
    from adversim.evaluation.metrics import attack_success_rate, perturbation_distance
    from adversim.evaluation import persistence

    def log(m):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {m}", flush=True)

    done: set[tuple] = set()
    if OUT.exists():
        prev = pd.read_csv(OUT, converters={"seed": str})
        ok = prev[prev["status"] == "ok"] if "status" in prev.columns else prev
        done = {(r.split, int(r.budget), r.seed) for r in ok.itertuples()}
        log(f"resume: {len(done)} cells already recorded in {OUT}")

    n_total = len(splits) * len(budgets) * len(seeds)
    n_done_this_run = 0

    for split in splits:
        log(f"Loading NSL-KDD (split={split}) ...")
        ds = NSLKDDDataset(split=split)
        ds.load_and_preprocess()
        mask = ds.feature_mask
        constraints = FeatureConstraints(mask=mask)

        mlp = MLPIDS(n_features=ds.n_features)
        mlp.load(model_path("nsl-kdd", split, "mlp", seed=0))

        X_all = ds.X_test[ds.y_test == 1]
        idx = np.random.RandomState(42).choice(len(X_all), min(N_SAMPLES, len(X_all)),
                                                replace=False)
        X = X_all[idx].astype(np.float32)
        det = mlp.predict(X).mean()
        log(f"{split}: {len(X)} attack samples, pre-attack detection {det:.2%}")

        # no_attack floor for this split (for QUERY_BUDGET.md's threshold definition)
        X_floor = constraints.apply(X, np.zeros_like(X))
        floor_asr = attack_success_rate(mlp, X_floor)
        pre = mlp.predict(X)
        floor_cond = float(np.mean(mlp.predict(X_floor)[pre == 1] == 0)) if (pre == 1).sum() else float("nan")
        log(f"{split}: no_attack floor raw={floor_asr:.4f} cond={floor_cond:.4f}")

        for budget in budgets:
            for seed in seeds:
                key = (split, budget, str(seed))
                if key in done:
                    log(f"skip (done) split={split} budget={budget} seed={seed}")
                    continue
                t0 = time.time()
                try:
                    set_all_seeds(seed)
                    counter = QueryCountingModel(mlp)
                    atk = RLAttack(counter, constraints, dataset=ds, algorithm="ppo",
                                    total_timesteps=budget)
                    atk.train(total_timesteps=budget, seed=seed)
                    X_adv = atk.generate(X)

                    asr = attack_success_rate(mlp, X_adv)
                    post = mlp.predict(X_adv)
                    detected = pre == 1
                    n_detected = int(detected.sum())
                    asr_cond = (float(np.mean(post[detected] == 0))
                                if n_detected else float("nan"))
                    l2 = perturbation_distance(X, X_adv, norm="l2")
                    elapsed = time.time() - t0

                    row = {
                        "split": split, "budget": budget, "seed": seed,
                        "asr": round(asr, 6), "asr_conditional": round(asr_cond, 6),
                        "n_detected_pre_attack": n_detected, "n": len(X),
                        "l2": round(l2, 6),
                        "queries_total": counter.n_queries,
                        "no_attack_floor_raw": round(floor_asr, 6),
                        "no_attack_floor_cond": round(floor_cond, 6),
                        "secs": round(elapsed, 1), "status": "ok",
                    }
                    pd.DataFrame([row]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)

                    persistence.save_cell(
                        root="results/per_sample_query_budget",
                        dataset="nsl-kdd", split=f"{split}_budget{budget}",
                        model_name="mlp", attack="rl_ppo", seed=seed,
                        X_clean=X, X_adv=X_adv,
                        y_true=np.ones(len(X), dtype=np.int32),
                        pred_clean=pre, pred_adv=post,
                        proba_clean=mlp.predict_proba(X), proba_adv=mlp.predict_proba(X_adv),
                        mutable_feature_names=[n for i, n in enumerate(ds.feature_names) if mask[i]],
                        attack_params={"total_timesteps": budget},
                        extra_meta={"budget": budget, "queries_total": counter.n_queries},
                    )

                    n_done_this_run += 1
                    log(f"[{n_done_this_run} this run] split={split} budget={budget:6d} seed={seed}  "
                        f"ASR={asr:.2%} cond={asr_cond:.2%} queries={counter.n_queries} ({elapsed:.0f}s)")
                except Exception as e:
                    pd.DataFrame([{
                        "split": split, "budget": budget, "seed": seed,
                        "status": f"FAILED: {e}",
                    }]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
                    log(f"FAIL split={split} budget={budget} seed={seed}: {e}")

    log(f"query budget sweep done ({n_done_this_run} cells this invocation, {n_total} total in scope)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
