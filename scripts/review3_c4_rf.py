"""Round 3, C4: Random Forest target, on both datasets.

    python scripts/review3_c4_rf.py sweep <dataset> <shard> <n_shards> <threads>
    python scripts/review3_c4_rf.py select <dataset> 0 1 <threads>
    python scripts/review3_c4_rf.py evaluate <dataset> 0 1 <threads>

JSMA and the gradient attacks do not apply to a forest, which the paper already
states, so NES is the attack throughout.

SHARDING, and why it is not a deviation. NES against a forest that resists runs
its full 200 iterations per flow and costs about 25 minutes per cell even at the
200-flow sample approved in PLAN.md Amendment 1. The sweep's cells are mutually
independent: each is one (target model, subset seed, size) combination attacked
on its own. Running them as several processes therefore computes exactly what
one process would compute, cell for cell, with the same per-cell RNG stream,
because each cell seeds itself before attacking. Nothing about the attack, the
model or the sample changes; only how many cells are in flight at once. This is
job-level parallelism, not a change to NES, and it is preferred over splitting
the per-sample loop inside NES precisely because that WOULD change the RNG
stream and so the numbers.

Each shard writes its own CSV; the analysis step merges them.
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
    OUT, SUBSET_SEEDS, attack_sample, conditional_asr, load_dataset,
    mass_concentration, quiet, read_results_csv, set_all_seeds, tier_pools_for,
    train_rf, write_csv,
)
from scripts.run_ratio_sweep import nested_ordering, nested_subset  # noqa: E402

RF_N_SAMPLES = 200          # PLAN.md Amendment 1
NESTED_MODELS = [0, 1, 2]
SIZES = {
    "nslkdd": [4, 8, 12, 16, 24, 32, 48],      # the committed NSL-KDD sweep
    "cicids": [4, 8, 12, 16, 22, 30, 38, 48],  # this round's CICIDS sizes
}
TIER1_SIZE = {"nslkdd": 16, "cicids": 22}
CKPT = ROOT / "models/saved"


def rf_for(ds, which: str, seed: int, n_threads: int, keep=None, tag=""):
    """Train (or reuse) a forest. Forests are not cached to disk: a 200-tree
    forest on 1.68M rows is large, and training is cheap next to the attack."""
    X = ds.X_train if keep is None else ds.X_train[:, keep]
    return train_rf(X, ds.y_train, seed=seed, n_jobs=n_threads)


def main() -> int:
    phase = sys.argv[1]
    which = sys.argv[2]
    shard = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    n_shards = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    n_threads = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    import torch
    torch.set_num_threads(n_threads)

    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.attacks.nes import NESAttack

    ds = load_dataset(which)
    names = ds.feature_names
    idx_of = {n: i for i, n in enumerate(names)}
    pools = tier_pools_for(which, names)
    X_attack = attack_sample(ds.X_test, ds.y_test, 1000)[:RF_N_SAMPLES]
    print(f"[C4/{phase}/{which}] shard {shard}/{n_shards}, "
          f"{len(X_attack)} attack flows, Tier1={len(pools[1])}", flush=True)

    # ------------------------------------------------------------- sweep
    if phase == "sweep":
        cells = [(m, s, sz) for m in NESTED_MODELS for s in SUBSET_SEEDS
                 for sz in SIZES[which]]
        # Shard so that neither half of the cost is duplicated. On CICIDS a
        # forest costs about 280 s to train and the attack is cheap (NES breaks
        # early at about 99% ASR), so shard BY MODEL and each shard trains one
        # forest. On NSL-KDD a forest trains in under a minute but the forest
        # resists, so the attack dominates at about 25 min per cell: shard BY
        # CELL for maximum parallelism and accept retraining the forest.
        shard_by = "model" if which == "cicids" else "cell"
        if shard_by == "model":
            mine = [c for c in cells
                    if NESTED_MODELS.index(c[0]) % n_shards == shard]
        else:
            mine = [c for i, c in enumerate(cells) if i % n_shards == shard]
        print(f"[C4/sweep/{which}] sharding by {shard_by}", flush=True)
        print(f"[C4/sweep/{which}] {len(mine)} of {len(cells)} cells in this shard",
              flush=True)
        out_name = f"c4_sweep_{which}_shard{shard}.csv"
        rows, done = [], set()
        if (OUT / out_name).exists():
            prev = read_results_csv(OUT / out_name)
            rows = prev.to_dict("records")
            done = {(int(r["model_seed"]), int(r["subset_seed"]), int(r["size"]))
                    for r in rows}

        forests: dict[int, object] = {}
        for (mseed, sseed, size) in mine:
            if (mseed, sseed, size) in done:
                continue
            if mseed not in forests:
                t0 = time.time()
                forests[mseed] = rf_for(ds, which, mseed, n_threads)
                print(f"  [sweep] forest {mseed} trained ({time.time()-t0:.0f}s)",
                      flush=True)
            rf = forests[mseed]
            set_all_seeds(sseed)
            subset = nested_subset(size, nested_ordering(sseed, pools))
            mask = np.zeros(len(names), dtype=bool)
            for nm in subset:
                mask[idx_of[nm]] = True
            cons = FeatureConstraints(mask=mask)
            t0 = time.time()
            set_all_seeds(sseed)
            with quiet():
                X_adv = NESAttack(rf, cons, sigma=0.01, iterations=200).generate(X_attack)
            raw, cond, det = conditional_asr(rf, X_attack, X_adv)
            conc = mass_concentration(X_attack, X_adv, np.where(mask)[0])
            off = np.abs(X_adv - X_attack)[:, ~mask]
            assert not off.size or off.max() <= 1e-9, "immutable feature moved"
            t1 = int(sum(1 for nm in subset if nm in pools[1]))
            rows.append({
                "dataset": which, "target": "rf", "arm": "nested", "attack": "nes",
                "model_seed": mseed, "subset_seed": sseed, "size": size,
                "asr_raw": raw, "asr_conditional": cond,
                "n": len(X_attack), "n_detected_pre_attack": det,
                "tier1": t1, "tier1_retention": t1 / size,
                "unconstrained_extension": size > len(pools[1]) + len(pools[2]),
                "normalised_entropy": conc["normalised_entropy"],
                "gini": conc["gini"],
                "linf_mean": float(np.abs(X_adv - X_attack).max(axis=1).mean()),
                "n_attack_flows": len(X_attack),
                "secs": round(time.time() - t0, 1), "shard": shard,
            })
            write_csv(rows, out_name)
            print(f"  [sweep m{mseed} s{sseed}] size={size:2d} cond={100*cond:6.2f}% "
                  f"t1={t1}/{size} ({time.time()-t0:.0f}s)", flush=True)
        print(f"[C4/sweep/{which}] shard {shard} done", flush=True)
        return 0

    # ------------------------------------------- hardening, select/evaluate
    tier1 = pools[1]

    def ablate_idx(drop):
        di = [names.index(f) for f in drop]
        return [i for i in range(len(names)) if i not in di]

    def run_arm(drop, seeds, label):
        keep = ablate_idx(drop) if drop else list(range(len(names)))
        kept = [names[i] for i in keep]
        red = np.array([n in (set(tier1) - set(drop)) for n in kept])
        cons = FeatureConstraints(mask=red)
        Xa = X_attack[:, keep]
        res = []
        for seed in seeds:
            t0 = time.time()
            rf = rf_for(ds, which, seed, n_threads, keep=keep if drop else None)
            set_all_seeds(0)
            with quiet():
                X_adv = NESAttack(rf, cons, sigma=0.01, iterations=200).generate(Xa)
            raw, cond, det = conditional_asr(rf, Xa, X_adv)
            from scripts.review3_common import full_classification_metrics, fpr
            pred = rf.predict(ds.X_test[:, keep] if drop else ds.X_test)
            met = full_classification_metrics(ds.y_test, pred)
            res.append({"seed": seed, "cond_pct": 100 * cond,
                        "n_successes": int(round(cond * det)),
                        "n_detected_pre_attack": det, **met,
                        "fpr": fpr(ds.y_test, pred),
                        "secs": round(time.time() - t0, 1), "_pred": pred})
            print(f"  [{label}] seed={seed} cond={100*cond:7.3f}% "
                  f"({int(round(cond*det))}/{det}) acc={met['accuracy']:.5f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        return res

    if phase == "select":
        # Shortlist by NES perturbation mass on forest 0, then ablate the top
        # singles and their pairs. Selected on a held-out slice of the training
        # partition, never the test fold, mirroring C3.
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import MinMaxScaler
        Xtr, Xva, ytr, yva = train_test_split(
            ds.X_train, ds.y_train, test_size=0.25, random_state=1337,
            stratify=ds.y_train)
        sc = MinMaxScaler().fit(Xtr)
        Xtr, Xva = sc.transform(Xtr).astype(np.float32), sc.transform(Xva).astype(np.float32)
        Xa = attack_sample(Xva, yva, 1000)[:RF_N_SAMPLES]
        print(f"[C4/select/{which}] sel_train {Xtr.shape} sel_val {Xva.shape}", flush=True)

        # ---------------------------------------------------- resume support
        # Same rationale as C3's: every quantity here is deterministic given a
        # seed (the split is fixed at random_state 1337, each forest by its
        # random_state, and NES is seeded with set_all_seeds(0) immediately
        # before each attack), so a row reused from disk equals what
        # recomputing it would give. It matters far more here than in C3: NES
        # against an NSL-KDD forest costs a measured ~20 minutes per attack
        # because the forest resists and NES never breaks early, so a full
        # select phase is about 8.4 hours and an interruption would otherwise
        # discard all of it.
        sel_csv = OUT / f"c4_selection_{which}.csv"
        sl_csv = OUT / f"c4_shortlist_{which}.csv"
        prev = read_results_csv(sel_csv) if sel_csv.exists() else None
        rows = prev.to_dict("records") if prev is not None and len(prev) else []
        done = {str(r["dropped"]): r for r in rows}
        shortlist, base = None, None
        if rows and sl_csv.exists():
            w_prev = read_results_csv(sl_csv)
            shortlist = w_prev.feature.tolist()[:4]
            base = np.array([float(rows[0]["sel_val_baseline_pct"])])
            print(f"[C4/select/{which}] resuming: {len(rows)} ablation(s) on "
                  f"disk, shortlist and sel_val baseline {base.mean():.3f}% "
                  f"reused", flush=True)
            print(f"[C4/select/{which}] shortlist {shortlist}", flush=True)

        if shortlist is None:
            rf0 = train_rf(Xtr, ytr, seed=0, n_jobs=n_threads)
            cons = FeatureConstraints(mask=ds.feature_mask)
            set_all_seeds(0)
            with quiet():
                Xadv = NESAttack(rf0, cons, sigma=0.01, iterations=200).generate(Xa)
            from scripts.review3_common import feature_weights
            w = sorted(feature_weights(Xa, Xadv, np.where(ds.feature_mask)[0], tier1),
                       key=lambda r: -r["mass_fraction"])
            write_csv([{"dataset": which, **r} for r in w], f"c4_shortlist_{which}.csv")
            shortlist = [r["feature"] for r in w[:4]]
            print(f"[C4/select/{which}] shortlist {shortlist}", flush=True)
        else:
            cons = FeatureConstraints(mask=ds.feature_mask)

        if base is None:
            base = []
            for seed in range(3):
                rf = train_rf(Xtr, ytr, seed=seed, n_jobs=n_threads)
                set_all_seeds(0)
                with quiet():
                    Xv = NESAttack(rf, cons, sigma=0.01, iterations=200).generate(Xa)
                base.append(100 * conditional_asr(rf, Xa, Xv)[1])
            base = np.array(base)

        def sel_abl(drop, kind):
            key = "+".join(drop)
            if key in done:
                r = done[key]
                vals = np.array([float(x) for x in
                                 str(r["per_seed_pct"]).split(";")])
                print(f"  [select] drop {key:34s} cond={vals.mean():7.3f}% "
                      f"red={float(r['reduction_x']):8.2f}x  (reused from disk)",
                      flush=True)
                return vals
            keep = ablate_idx(drop)
            kept = [names[i] for i in keep]
            red = np.array([n in (set(tier1) - set(drop)) for n in kept])
            c2 = FeatureConstraints(mask=red)
            Xa2 = Xa[:, keep]
            vals = []
            for seed in range(3):
                rf = train_rf(Xtr[:, keep], ytr, seed=seed, n_jobs=n_threads)
                set_all_seeds(0)
                with quiet():
                    Xv = NESAttack(rf, c2, sigma=0.01, iterations=200).generate(Xa2)
                vals.append(100 * conditional_asr(rf, Xa2, Xv)[1])
            vals = np.array(vals)
            rows.append({"dataset": which, "phase": kind, "dropped": "+".join(drop),
                         "n_dropped": len(drop), "sel_val_baseline_pct": base.mean(),
                         "sel_val_ablated_pct": vals.mean(),
                         "reduction_x": base.mean() / vals.mean() if vals.mean() else np.inf,
                         "per_seed_pct": ";".join(f"{v:.4f}" for v in vals)})
            done[key] = rows[-1]
            write_csv(rows, f"c4_selection_{which}.csv")
            print(f"  [select] drop {'+'.join(drop):34s} cond={vals.mean():7.3f}% "
                  f"red={rows[-1]['reduction_x']:8.2f}x", flush=True)
            return vals

        singles = {f: sel_abl([f], "single") for f in shortlist}
        top = sorted(shortlist, key=lambda f: -(base.mean() / singles[f].mean()
                                                if singles[f].mean() else np.inf))[:3]
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                sel_abl([top[i], top[j]], "pair")
        pairs = [r for r in rows if r["n_dropped"] == 2]
        best = max(pairs, key=lambda r: r["reduction_x"])
        write_csv([{"dataset": which, "native_pair": best["dropped"],
                    "shortlist": ";".join(shortlist),
                    "sel_val_reduction_x": best["reduction_x"]}],
                  f"c4_native_pair_{which}.csv")
        print(f"[C4/select/{which}] native pair: {best['dropped']}", flush=True)
        print("C4 select done", flush=True)
        return 0

    if phase == "evaluate":
        from scipy.stats import mannwhitneyu, ttest_ind
        from scripts.review3_common import SEEDS, boot_ratio_ci, cliffs_delta
        rng = np.random.default_rng(20261118)

        if which == "nslkdd":
            mlp_pair = ["num_root", "num_access_files"]
        else:
            mlp_pair = read_results_csv(OUT / "c3_selection_outcome.csv").chosen_pair.iloc[0].split("+")
        native = read_results_csv(OUT / f"c4_native_pair_{which}.csv").native_pair.iloc[0].split("+")
        print(f"[C4/evaluate/{which}] MLP-selected {mlp_pair}, native {native}", flush=True)

        # C1's Random Forest arm is EXACTLY this baseline: same forests
        # (seeds 0-9, 200 trees, random_state=seed), same 200-flow subset of
        # the same RandomState(42) draw, same full feature mask, same NES
        # attack seed 0. Reuse it rather than recomputing, which on NSL-KDD
        # alone is about four hours of NES against a forest that resists.
        c1 = OUT / f"c1_baseline_{which}.csv"
        base = None
        if c1.exists():
            d = read_results_csv(c1)
            d = d[(d.target == "rf") & (d.n_attack_flows == RF_N_SAMPLES)]
            if len(d) == len(SEEDS):
                base = [{"seed": int(r.training_seed),
                         "cond_pct": 100 * r.nes_asr_conditional,
                         "n_successes": int(round(r.nes_asr_conditional
                                                  * r.nes_n_detected_pre_attack)),
                         "n_detected_pre_attack": int(r.nes_n_detected_pre_attack),
                         "accuracy": r.accuracy, "precision": r.precision,
                         "recall": r.recall, "f1": r.f1, "fpr": r.fpr,
                         "secs": r.nes_secs, "_pred": None}
                        for _, r in d.sort_values("training_seed").iterrows()]
                print(f"  [baseline] reusing C1's {len(base)} forests "
                      f"(identical arm, see comment)", flush=True)
        if base is None:
            base = run_arm([], SEEDS, "baseline")
        b = np.array([r["cond_pct"] for r in base])
        out_rows, per_seed = [], []
        for nm, pair in (("MLP-selected pair", mlp_pair), ("RF-native pair", native)):
            if set(pair) == set(mlp_pair) and nm == "RF-native pair":
                print("  native pair is identical to the MLP-selected pair", flush=True)
            arm = run_arm(pair, SEEDS, nm)
            a = np.array([r["cond_pct"] for r in arm])
            pt, lo, hi, inf = boot_ratio_ci(b, a, rng)
            out_rows.append({
                "dataset": which, "target": "rf", "comparison": nm,
                "pair": "+".join(pair),
                "same_as_mlp_pair": set(pair) == set(mlp_pair),
                "n_seeds_per_arm": len(SEEDS),
                "baseline_mean_pct": b.mean(), "ablated_mean_pct": a.mean(),
                "ablated_sd_pp": a.std(ddof=1),
                "baseline_total_evasions": sum(r["n_successes"] for r in base),
                "ablated_total_evasions": sum(r["n_successes"] for r in arm),
                "ablated_evasions_per_seed": ";".join(str(r["n_successes"]) for r in arm),
                "point_reduction_x": pt, "boot_lo_x": lo, "boot_hi_x": hi,
                "share_infinite": inf,
                "welch_p": float(ttest_ind(a, b, equal_var=False).pvalue),
                "mwu_p": float(mannwhitneyu(a, b, alternative="two-sided").pvalue),
                "cliffs_delta": cliffs_delta(a, b),
                "delta_accuracy": np.mean([r["accuracy"] for r in arm])
                                  - np.mean([r["accuracy"] for r in base]),
                "delta_f1": np.mean([r["f1"] for r in arm])
                            - np.mean([r["f1"] for r in base]),
                "B1_lower_bound_above_3": bool(lo > 3),
            })
            write_csv(out_rows, f"c4_reduction_{which}.csv")
            per_seed += [{k: v for k, v in r.items() if k != "_pred"}
                         | {"arm": nm, "dataset": which} for r in arm]
        per_seed += [{k: v for k, v in r.items() if k != "_pred"}
                     | {"arm": "baseline", "dataset": which} for r in base]
        write_csv(per_seed, f"c4_per_seed_{which}.csv")
        print("C4 evaluate done", flush=True)
        return 0

    raise ValueError(f"unknown phase {phase!r}")


if __name__ == "__main__":
    sys.exit(main())
