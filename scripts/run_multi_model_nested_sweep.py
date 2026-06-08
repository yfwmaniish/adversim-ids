"""Part 1 -- multi-model nested sweep.

The 560-cell ratio sweep (scripts/run_ratio_sweep.py, untouched by this
script) used one fixed target checkpoint. An earlier check (Issue 2) found that
retraining the same full-feature MLP architecture 5 times (same data, same
code, only the training seed differs) produces JSMA conditional ASR ranging
7.7%-40.8% on the random split -- a spread comparable in magnitude to the
nested arm's own dose-response range (1.82%-28.82% for JSMA across mask
sizes). This script asks whether the nested arm's monotonic dose-response
(Spearman rho = +1.000, single model) survives across independently trained
target models, or whether it is a property of the one checkpoint the
original sweep happened to use.

Repeats the NESTED ARM ONLY (not random/best_first/worst_first -- those are
unaffected by this question) across 3 independently trained
target models: models/saved/mlp_nslkdd_random_fullfeature_seed{0,1,2}.pt.
These are the first 3 (by seed order, not outcome-selected) of the 5
full-feature MLPs already trained from scratch earlier (Issue 2,
scripts/measure_fullfeature_seedmatched.py) -- genuinely different training
seeds, checkpoints already on disk, seeds recorded in their filenames. No
new training needed; this only requires seeds 0/1/2 already existing, which
they do.

Sizes, subset seeds (5, same nested per-seed tier-shuffle construction),
attacks (fgsm/pgd/jsma/nes) and all other parameters are identical to the
existing sweep. Imports nested_ordering/nested_subset/set_all_seeds directly
from scripts/run_ratio_sweep.py rather than reimplementing them, so the
subset-construction logic cannot drift from the original sweep's.

3 models x 7 sizes x 5 subset seeds x 4 attacks = 420 cells. Persisted,
resumable (skips (target_seed, size, seed, attack) cells already recorded
with status "ok").

Does not modify run_ratio_sweep.py, any attack implementation, tier
definitions, or the constraint mask. Does not touch results/ratio_sweep*.csv
or its per-sample directory -- entirely separate output paths.
"""
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from run_ratio_sweep import (  # noqa: E402
    nested_ordering, nested_subset, set_all_seeds, SIZES, ATTACKS,
)

TARGET_SEEDS = [0, 1, 2]
N_SUBSET_SEEDS = 5
N_SAMPLES = 1000
OUT = Path("results/multi_model_nested_sweep.csv")
PER_SAMPLE_ROOT = "results/per_sample_multi_model_sweep"


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-seeds", default=",".join(str(s) for s in TARGET_SEEDS))
    ap.add_argument("--sizes", default=",".join(str(s) for s in SIZES))
    ap.add_argument("--subset-seeds", type=int, default=N_SUBSET_SEEDS)
    ap.add_argument("--attacks", default=",".join(ATTACKS))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    target_seeds = [int(s) for s in args.target_seeds.split(",")]
    sizes = [int(s) for s in args.sizes.split(",")]
    attacks = [a for a in args.attacks.split(",") if a]
    n_subset_seeds = args.subset_seeds
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def log(m):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {m}", flush=True)

    done: set[tuple] = set()
    if out.exists():
        prev = pd.read_csv(out, converters={"attack": str, "seed": str, "target_seed": str})
        ok = prev[prev["status"] == "ok"] if "status" in prev.columns else prev
        done = {
            (int(r.target_seed), int(r.size), r.seed, r.attack)
            for r in ok.itertuples()
        }
        log(f"resume: {len(done)} cells already recorded in {out}")

    from adversim.data.nslkdd import NSLKDDDataset
    from adversim.models.mlp import MLPIDS
    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.evaluation.metrics import attack_success_rate, perturbation_distance
    from adversim.evaluation import persistence
    from adversim.constraints.tiers import tier_pools, tier_breakdown
    from adversim.attacks.fgsm import FGSMAttack
    from adversim.attacks.pgd import PGDAttack
    from adversim.attacks.jsma import JSMAAttack
    from adversim.attacks.nes import NESAttack

    log("Loading NSL-KDD (random split) ...")
    ds = NSLKDDDataset(split="random")
    ds.load_and_preprocess()
    feature_names = ds.feature_names
    name_to_idx = {n: i for i, n in enumerate(feature_names)}
    pools = tier_pools(feature_names)
    log(f"tier pools: Tier1={len(pools[1])} Tier1+2={len(pools[1])+len(pools[2])} "
        f"Tier1+2+3={sum(len(v) for v in pools.values())}")

    X_all = ds.X_test[ds.y_test == 1]
    idx = np.random.RandomState(42).choice(len(X_all), min(N_SAMPLES, len(X_all)),
                                            replace=False)
    X = X_all[idx].astype(np.float32)
    log(f"{len(X)} attack samples (identical draw to run_ratio_sweep.py: "
        f"RandomState(42) over X_test[y_test==1])")

    def build_attack(mlp, name, constraints):
        if name == "fgsm":
            return FGSMAttack(mlp, constraints, eps=0.1)
        if name == "pgd":
            return PGDAttack(mlp, constraints, eps=0.1, max_iter=100)
        if name == "jsma":
            return JSMAAttack(mlp, constraints, theta=0.1, gamma=1.0)
        if name == "nes":
            return NESAttack(mlp, constraints, iterations=200, sigma=0.01)
        raise ValueError(name)

    ATTACK_PARAMS = {
        "fgsm": {"eps": 0.1}, "pgd": {"eps": 0.1, "max_iter": 100},
        "jsma": {"theta": 0.1, "gamma": 1.0}, "nes": {"iterations": 200, "sigma": 0.01},
    }

    n_total = len(target_seeds) * len(sizes) * n_subset_seeds * len(attacks)
    n_done_this_run = 0

    for target_seed in target_seeds:
        ckpt = f"models/saved/mlp_nslkdd_random_fullfeature_seed{target_seed}.pt"
        log(f"=== target model seed={target_seed} ({ckpt}) ===")
        mlp = MLPIDS(n_features=ds.n_features)
        mlp.load(ckpt)

        for size in sizes:
            for seed in range(n_subset_seeds):
                set_all_seeds(seed)
                subset = nested_subset(size, nested_ordering(seed, pools))
                mask = np.zeros(len(feature_names), dtype=bool)
                for name in subset:
                    mask[name_to_idx[name]] = True
                constraints = FeatureConstraints(mask=mask)
                tiers = tier_breakdown(subset)

                for attack in attacks:
                    key = (target_seed, size, str(seed), attack)
                    if key in done:
                        continue
                    t0 = time.time()
                    try:
                        set_all_seeds(seed)
                        atk = build_attack(mlp, attack, constraints)
                        X_adv = atk.generate(X)

                        if attack in ("fgsm", "pgd"):
                            eps = ATTACK_PARAMS[attack]["eps"]
                            delta = X_adv - X
                            max_abs = float(np.max(np.abs(delta)))
                            if max_abs > eps + 1e-6:
                                raise RuntimeError(
                                    f"epsilon bound violated: max|delta|={max_abs:.6f} "
                                    f"> eps+1e-6={eps + 1e-6:.6f}"
                                )
                            immutable_delta = np.abs(delta)[:, ~mask]
                            if immutable_delta.size and immutable_delta.max() > 1e-9:
                                raise RuntimeError(
                                    "mutable-set containment violated: non-zero "
                                    "delta on an immutable feature"
                                )

                        pre = mlp.predict(X)
                        post = mlp.predict(X_adv)
                        asr = attack_success_rate(mlp, X_adv)
                        detected = pre == 1
                        n_detected = int(detected.sum())
                        asr_cond = (float(np.mean(post[detected] == 0))
                                    if n_detected else float("nan"))
                        l2 = perturbation_distance(X, X_adv, norm="l2")
                        linf = perturbation_distance(X, X_adv, norm="linf")
                        elapsed = time.time() - t0

                        row = {
                            "target_seed": target_seed,
                            "target_checkpoint": ckpt,
                            "size": size, "ratio": round(size / len(feature_names), 6),
                            "arm": "nested", "seed": seed, "attack": attack,
                            "asr": round(asr, 6), "asr_conditional": round(asr_cond, 6),
                            "n_detected_pre_attack": n_detected,
                            "l2": round(l2, 6), "linf": round(linf, 6),
                            "n": len(X),
                            "tier1": tiers["tier1"], "tier2": tiers["tier2"],
                            "tier3": tiers["tier3"],
                            "subset_features": ";".join(subset),
                            "secs": round(elapsed, 1), "status": "ok",
                        }
                        pd.DataFrame([row]).to_csv(out, mode="a",
                                                    header=not out.exists(), index=False)

                        proba_clean = mlp.predict_proba(X)
                        proba_adv = mlp.predict_proba(X_adv)
                        persistence.save_cell(
                            root=PER_SAMPLE_ROOT,
                            dataset="nsl-kdd",
                            split=f"multimodel_seed{target_seed}_size{size}_nested",
                            model_name="mlp", attack=attack, seed=seed,
                            X_clean=X, X_adv=X_adv,
                            y_true=np.ones(len(X), dtype=np.int32),
                            pred_clean=pre, pred_adv=post,
                            proba_clean=proba_clean, proba_adv=proba_adv,
                            mutable_feature_names=subset,
                            attack_params=ATTACK_PARAMS.get(attack, {}),
                            extra_meta={
                                "target_seed": target_seed, "target_checkpoint": ckpt,
                                "size": size, "arm": "nested", "ratio": row["ratio"],
                                "tiers": tiers, "asr": row["asr"],
                            },
                        )

                        n_done_this_run += 1
                        log(f"[{n_done_this_run}/{n_total - len(done)} this run] "
                            f"target_seed={target_seed} size={size:2d} seed={seed} "
                            f"{attack:4s}  ASR={asr:.2%} cond={asr_cond:.2%} "
                            f"L2={l2:.4f} tiers=(t1={tiers['tier1']},t2={tiers['tier2']},"
                            f"t3={tiers['tier3']}) ({elapsed:.0f}s)")
                    except Exception as e:
                        pd.DataFrame([{
                            "target_seed": target_seed, "size": size, "seed": seed,
                            "attack": attack, "status": f"FAILED: {e}",
                        }]).to_csv(out, mode="a", header=not out.exists(), index=False)
                        log(f"FAIL target_seed={target_seed} size={size} seed={seed} "
                            f"{attack}: {e}")

    footprint = persistence.directory_footprint_bytes(PER_SAMPLE_ROOT)
    log(f"per-sample footprint: {PER_SAMPLE_ROOT} = {footprint / 1e6:.1f} MB")
    log(f"multi-model nested sweep done ({n_done_this_run} cells run this invocation, "
        f"{n_total} total in scope)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
