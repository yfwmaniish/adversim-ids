"""Round 3, C2: nested feature-ratio sweep on CICIDS2017, MLP target.

Mirrors the committed NSL-KDD design in scripts/run_ratio_sweep.py so that the
composition test (Finding 3) and the bounding comparison (Finding 4) can be
repeated on a second dataset. The subset-selection helpers are IMPORTED from
that script, not reimplemented:

    eligible_pool, nested_ordering, nested_subset, select_subset,
    compute_saliency

`eligible_pool` gates on tier sizes rather than hardcoded numbers, so with the
CICIDS pools it gates at 22 (Tier 1) and 38 (Tier 1 and 2) automatically, which
is the rule this round specifies. Nothing in that module needed changing.

Attack parameters are the committed sweep's, which are identical to the ones
PLAN.md pre-registered (PGDAttack's eps_step defaults to 0.01).

Arms:
  nested       5 subset seeds x 3 independently trained target models, 4 attacks
  model0arms   model 0 only: random (5 seeds), best_first, worst_first

Sizes: 4, 8, 12, 16, 22 (= Tier 1), 30, 38 (= Tier 1 and 2), 48 (unconstrained
extension, labelled as such in the output).

Resumable: skips any cell already present in its output CSV, and checkpoints
after every cell.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.review3_common import (  # noqa: E402
    N_SAMPLES, OUT, SUBSET_SEEDS, attack_sample, conditional_asr,
    load_dataset, mass_concentration, quiet, set_all_seeds, tier_pools_for,
    write_csv,
)
from scripts.run_ratio_sweep import (  # noqa: E402  committed helpers, reused
    compute_saliency, eligible_pool, nested_ordering, nested_subset,
    select_subset,
)

SIZES = [4, 8, 12, 16, 22, 30, 38, 48]
ATTACKS = ["fgsm", "pgd", "jsma", "nes"]
NESTED_MODELS = [0, 1, 2]
TIER1_SIZE = 22
TIER12_SIZE = 38
CKPT = ROOT / "models/saved"


def load_mlp(ds, seed: int):
    from adversim.models.mlp import MLPIDS
    ck = CKPT / f"r3_mlp_cicids_seed{seed}.pt"
    if not ck.exists():
        raise FileNotFoundError(
            f"{ck} missing. Run scripts/review3_c1_baseline.py cicids first; "
            "C2 reuses C1's target models rather than retraining them."
        )
    m = MLPIDS(n_features=ds.n_features)
    m.load(ck)
    return m


def main() -> int:
    group = sys.argv[1] if len(sys.argv) > 1 else "nested"
    n_threads = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    import torch
    torch.set_num_threads(n_threads)

    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.attacks.fgsm import FGSMAttack
    from adversim.attacks.pgd import PGDAttack
    from adversim.attacks.jsma import JSMAAttack
    from adversim.attacks.nes import NESAttack
    from adversim.constraints.tiers_cicids import tier_breakdown

    ds = load_dataset("cicids")
    names = ds.feature_names
    idx_of = {n: i for i, n in enumerate(names)}
    pools = tier_pools_for("cicids", names)
    X = attack_sample(ds.X_test, ds.y_test, N_SAMPLES)
    print(f"[C2/{group}] pools Tier1={len(pools[1])} Tier2={len(pools[2])} "
          f"Tier3={len(pools[3])}, {len(X)} attack flows", flush=True)

    out_name = f"c2_sweep_{group}.csv"
    rows: list[dict] = []
    done: set[tuple] = set()
    if (OUT / out_name).exists():
        prev = pd.read_csv(OUT / out_name)
        rows = prev.to_dict("records")
        done = {(r["arm"], int(r["model_seed"]), str(r["subset_seed"]),
                 int(r["size"]), r["attack"]) for r in rows}
        print(f"[C2/{group}] resuming, {len(done)} cells already done", flush=True)

    def build(name, cons, model):
        if name == "fgsm":
            return FGSMAttack(model, cons, eps=0.1)
        if name == "pgd":
            return PGDAttack(model, cons, eps=0.1, max_iter=100)
        if name == "jsma":
            return JSMAAttack(model, cons, theta=0.1, gamma=1.0)
        if name == "nes":
            return NESAttack(model, cons, iterations=200, sigma=0.01)
        raise ValueError(name)

    # (arm, model_seed, subset_seed) cells to run
    if group == "nested":
        cells = [("nested", m, s) for m in NESTED_MODELS for s in SUBSET_SEEDS]
    elif group == "model0arms":
        cells = ([("random", 0, s) for s in SUBSET_SEEDS]
                 + [("best_first", 0, 0), ("worst_first", 0, 0)])
    else:
        raise ValueError("group must be 'nested' or 'model0arms'")

    saliency_rank_cache: dict[int, list[str]] = {}
    model_cache: dict[int, object] = {}

    for arm, mseed, sseed in cells:
        if mseed not in model_cache:
            model_cache[mseed] = load_mlp(ds, mseed)
        model = model_cache[mseed]
        if arm in ("best_first", "worst_first") and mseed not in saliency_rank_cache:
            sal = compute_saliency(model, X, names)
            saliency_rank_cache[mseed] = sorted(names, key=lambda n: -sal[n])
            print(f"[C2/{group}] top-5 by saliency (model {mseed}): "
                  f"{saliency_rank_cache[mseed][:5]}", flush=True)

        for size in SIZES:
            set_all_seeds(sseed)
            if arm == "nested":
                subset = nested_subset(size, nested_ordering(sseed, pools))
            else:
                subset = select_subset(arm, size, eligible_pool(size, pools),
                                       sseed, saliency_rank_cache.get(mseed, names))
            mask = np.zeros(len(names), dtype=bool)
            for nm in subset:
                mask[idx_of[nm]] = True
            cons = FeatureConstraints(mask=mask)
            tb = tier_breakdown(subset)
            mut_idx = np.where(mask)[0]

            for attack in ATTACKS:
                key = (arm, mseed, str(sseed), size, attack)
                if key in done:
                    continue
                t0 = time.time()
                set_all_seeds(sseed)
                with quiet():
                    X_adv = build(attack, cons, model).generate(X)
                raw, cond, det = conditional_asr(model, X, X_adv)
                conc = mass_concentration(X, X_adv, mut_idx)
                # containment invariant: immutable features must not move
                off = np.abs(X_adv - X)[:, ~mask]
                assert not off.size or off.max() <= 1e-9, \
                    f"immutable feature moved in cell {key}"
                delta = np.abs(X_adv - X)
                rows.append({
                    "linf_mean": float(delta.max(axis=1).mean()),
                    "linf_max": float(delta.max()),
                    "l2_mean": float(np.linalg.norm(X_adv - X, axis=1).mean()),
                    "n_features_moved_mean": float((delta > 1e-9).sum(axis=1).mean()),
                    "dataset": "cicids", "arm": arm, "model_seed": mseed,
                    "subset_seed": sseed, "size": size, "attack": attack,
                    "asr_raw": raw, "asr_conditional": cond,
                    "n": len(X), "n_detected_pre_attack": det,
                    "tier1": tb["tier1"], "tier2": tb["tier2"], "tier3": tb["tier3"],
                    "tier1_retention": tb["tier1"] / size,
                    "pool_gate": ("tier1" if size <= TIER1_SIZE else
                                  "tier1+2" if size <= TIER12_SIZE else "all tiers"),
                    "unconstrained_extension": size > TIER12_SIZE,
                    "normalised_entropy": conc["normalised_entropy"],
                    "gini": conc["gini"],
                    "n_features_with_mass": conc["n_features_with_mass"],
                    "n_threads": n_threads, "secs": round(time.time() - t0, 1),
                })
                done.add(key)
                write_csv(rows, out_name)
                print(f"  [{arm} m{mseed} s{sseed}] size={size:2d} {attack:4s} "
                      f"cond={100*cond:6.2f}%  t1={tb['tier1']:2d}/{size:2d} "
                      f"({time.time()-t0:.0f}s)", flush=True)

    print(f"[C2/{group}] C2 done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
