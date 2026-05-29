"""Mutable-ratio sweep (Stage D) -- the primary experiment.

Varies how many NSL-KDD features are mutable, on a single fixed dataset,
model and attack set, to separate "how many features are open" from "which
dataset/model/attack this happens to be" -- the two datasets used elsewhere
in this project (NSL-KDD, CICIDS2017) differ in era, semantics, class
balance and feature count as well as in mutable ratio, so any relationship
between ratio and ASR observed by comparing them is confounded. This sweep
holds everything but the mask fixed.

Four selection arms per mask size (see adversim/constraints/tiers.py for the
tier-gating rule that keeps sizes <=16 restricted to the existing Tier 1
mutable set):
  - random:      uniformly sampled subset of the size-appropriate tier pool.
                 Each seed draws an independent subset -- this isolates "how
                 many" from "which", but does NOT nest: a size-48 draw is not
                 guaranteed to contain any particular size-16 draw's features,
                 so it confounds subset size with subset composition. See
                 `nested` below for the arm that isolates size alone.
  - best-first:  features added by descending saliency (mean |d(attack_logit
                 - benign_logit)/dx| on the clean model), ranked ONCE over
                 the full 122-feature space and held fixed across all sizes;
                 each size takes the top-K from that fixed ranking, filtered
                 to the size's eligible tier pool. Upper bound.
                 worst-first is the same ranking, ascending. Lower bound.
  - nested:      Issue 1. One random ordering per seed over the full
                 122 features, constructed by shuffling Tier 1, Tier 2 and
                 Tier 3 independently (same seed) and concatenating
                 shuffled-Tier1 + shuffled-Tier2 + shuffled-Tier3 -- so the
                 ordering always exhausts Tier 1 before touching Tier 2, and
                 Tier 2 before Tier 3, but is otherwise random within each
                 tier. Each mask size takes the first `size` features of that
                 seed's ordering, so subset(4) subset(8) ... subset(48) for a
                 given seed by construction. Unlike `random`, a larger size
                 can only ADD features here, never swap one Tier-1 feature for
                 a different one -- so any ASR change with size is
                 attributable to dilution of a fixed feature set, not to
                 losing access to a feature the attack depended on. This is
                 the arm that actually isolates "how many" from "which";
                 `random` conflates them for any attack that depends on
                 specific features (see RATIO_SWEEP.md).

For best-first/worst-first the subset at a given size is identical across
all 5 "seeds" (nothing about the subset is stochastic there), so FGSM/PGD/
JSMA rows are expected to be bit-identical across those 5 seeds by
construction -- this is disclosed in RATIO_SWEEP.md rather than treated as a
bug. NES and every random-arm and nested-arm cell carry genuine seed-to-seed
variation (nested's *ordering* is seed-dependent even though it's a fixed
prefix scheme, since Tier1/2/3 are shuffled per seed before truncating).

Resumable: completed (size, arm, seed, attack) cells are skipped.

Usage:
    python scripts/run_ratio_sweep.py
    python scripts/run_ratio_sweep.py --sizes 4,8 --arms random --attacks fgsm
    python scripts/run_ratio_sweep.py --arms nested
"""

import argparse
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SIZES = [4, 8, 12, 16, 24, 32, 48]
ARMS = ["random", "best_first", "worst_first"]
ATTACKS = ["fgsm", "pgd", "jsma", "nes"]


def set_all_seeds(s: int) -> None:
    import torch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def eligible_pool(size: int, pools: dict[int, list[str]]) -> list[str]:
    """Tier-gating rule: sizes <=16 -> Tier1 only; <=28 -> Tier1+2; else all."""
    if size <= len(pools[1]):
        return list(pools[1])
    if size <= len(pools[1]) + len(pools[2]):
        return list(pools[1]) + list(pools[2])
    return list(pools[1]) + list(pools[2]) + list(pools[3])


def compute_saliency(mlp, X: np.ndarray, feature_names: list[str]) -> dict[str, float]:
    """Mean |d(attack_logit - benign_logit)/dx| over X, on the clean model.

    A generic saliency measure computed independently here -- this does not
    call into adversim/attacks/jsma.py or any other attack implementation.
    """
    import torch

    mlp.model.eval()
    X_t = torch.tensor(X, dtype=torch.float32, requires_grad=True)
    logits = mlp.model(X_t)
    margin = (logits[:, 1] - logits[:, 0]).sum()
    margin.backward()
    grad = X_t.grad.detach().numpy()
    mean_abs_grad = np.abs(grad).mean(axis=0)
    return {name: float(mean_abs_grad[i]) for i, name in enumerate(feature_names)}


def select_subset(arm: str, size: int, pool: list[str], seed: int,
                   saliency_rank: list[str]) -> list[str]:
    if arm == "random":
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(pool), size=min(size, len(pool)), replace=False)
        return [pool[i] for i in idx]
    pool_set = set(pool)
    ranked_in_pool = [f for f in saliency_rank if f in pool_set]
    if arm == "best_first":
        return ranked_in_pool[:size]
    if arm == "worst_first":
        return ranked_in_pool[::-1][:size]
    raise ValueError(arm)


def nested_ordering(seed: int, pools: dict[int, list[str]]) -> list[str]:
    """One per-seed ordering over all 122 features, Tier1 < Tier2 < Tier3,
    shuffled within each tier. Prefixes of this ordering are nested subsets
    by construction -- see module docstring, Issue 1."""
    rng = np.random.RandomState(seed)
    ordering: list[str] = []
    for tier in (1, 2, 3):
        names = list(pools[tier])
        rng.shuffle(names)
        ordering.extend(names)
    return ordering


def nested_subset(size: int, ordering: list[str]) -> list[str]:
    return ordering[:size]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default=",".join(str(s) for s in SIZES))
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--attacks", default=",".join(ATTACKS))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n-samples", type=int, default=1000)
    ap.add_argument("--out", default="results/ratio_sweep.csv")
    ap.add_argument("--persist", default=True, action=argparse.BooleanOptionalAction)
    ap.add_argument("--per-sample-root", default="results/per_sample_ratio_sweep")
    ap.add_argument("--assert-eps-bound", default=True, action=argparse.BooleanOptionalAction)
    args = ap.parse_args()

    sizes = [int(s) for s in args.sizes.split(",")]
    arms = [a for a in args.arms.split(",") if a]
    attacks = [a for a in args.attacks.split(",") if a]
    seeds = list(range(args.seeds))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def log(m):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {m}", flush=True)

    done: set[tuple] = set()
    if out.exists():
        prev = pd.read_csv(out, converters={"attack": str, "arm": str, "seed": str})
        ok = prev[prev["status"] == "ok"] if "status" in prev.columns else prev
        done = {(int(r.size), r.arm, r.seed, r.attack) for r in ok.itertuples()}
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

    mlp = MLPIDS(n_features=ds.n_features)
    mlp.load("models/saved/mlp_nslkdd.pt")

    X_all = ds.X_test[ds.y_test == 1]
    idx = np.random.RandomState(42).choice(len(X_all), min(args.n_samples, len(X_all)),
                                            replace=False)
    X = X_all[idx].astype(np.float32)
    log(f"{len(X)} attack samples")

    log("Computing global saliency ranking (once) ...")
    saliency = compute_saliency(mlp, X, feature_names)
    saliency_rank = sorted(feature_names, key=lambda n: -saliency[n])
    log(f"top-5 by saliency: {saliency_rank[:5]}")

    def build_attack(name, constraints):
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

    n_total = len(sizes) * len(arms) * len(seeds) * len(attacks)
    n_done_this_run = 0

    for size in sizes:
        pool = eligible_pool(size, pools)
        for arm in arms:
            for seed in seeds:
                set_all_seeds(seed)
                if arm == "nested":
                    # Ignores the size-gated `pool` entirely -- nested's own
                    # per-seed ordering already respects tier precedence by
                    # construction (see nested_ordering docstring).
                    subset = nested_subset(size, nested_ordering(seed, pools))
                else:
                    subset = select_subset(arm, size, pool, seed, saliency_rank)
                mask = np.zeros(len(feature_names), dtype=bool)
                for name in subset:
                    mask[name_to_idx[name]] = True
                constraints = FeatureConstraints(mask=mask)
                tiers = tier_breakdown(subset)

                for attack in attacks:
                    key = (size, arm, str(seed), attack)
                    if key in done:
                        continue
                    t0 = time.time()
                    try:
                        set_all_seeds(seed)
                        atk = build_attack(attack, constraints)
                        X_adv = atk.generate(X)

                        if args.assert_eps_bound and attack in ("fgsm", "pgd"):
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
                            "size": size, "ratio": round(size / len(feature_names), 6),
                            "arm": arm, "seed": seed, "attack": attack,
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

                        if args.persist:
                            proba_clean = mlp.predict_proba(X)
                            proba_adv = mlp.predict_proba(X_adv)
                            persistence.save_cell(
                                root=args.per_sample_root,
                                dataset="nsl-kdd", split=f"ratio_size{size}_{arm}",
                                model_name="mlp", attack=attack, seed=seed,
                                X_clean=X, X_adv=X_adv,
                                y_true=np.ones(len(X), dtype=np.int32),
                                pred_clean=pre, pred_adv=post,
                                proba_clean=proba_clean, proba_adv=proba_adv,
                                mutable_feature_names=subset,
                                attack_params=ATTACK_PARAMS.get(attack, {}),
                                extra_meta={
                                    "size": size, "arm": arm, "ratio": row["ratio"],
                                    "tiers": tiers, "asr": row["asr"],
                                },
                            )

                        n_done_this_run += 1
                        log(f"[{n_done_this_run} new this run] size={size:2d} arm={arm:11s} "
                            f"seed={seed} {attack:4s}  ASR={asr:.2%} cond={asr_cond:.2%} "
                            f"L2={l2:.4f} tiers=(t1={tiers['tier1']},t2={tiers['tier2']},"
                            f"t3={tiers['tier3']}) ({elapsed:.0f}s)")
                    except Exception as e:
                        pd.DataFrame([{
                            "size": size, "arm": arm, "seed": seed, "attack": attack,
                            "status": f"FAILED: {e}",
                        }]).to_csv(out, mode="a", header=not out.exists(), index=False)
                        log(f"FAIL size={size} arm={arm} seed={seed} {attack}: {e}")

    if args.persist:
        footprint = persistence.directory_footprint_bytes(args.per_sample_root)
        log(f"per-sample footprint: {args.per_sample_root} = {footprint / 1e6:.1f} MB")

    log(f"ratio sweep done ({n_done_this_run} cells run this invocation, "
        f"{n_total} total in scope)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
