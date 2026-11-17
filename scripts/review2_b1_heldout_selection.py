"""B1: held-out selection split, addressing selection leakage.

The committed hardening result chose `num_root` and `num_access_files` using
the same data the reduction was then measured on. This script repeats the
paper's own selection procedure (perturbation mass to shortlist, then ablate
and remeasure) on a partition that is disjoint from every evaluation set, and
then evaluates the pair it picks on data the selection never saw.

Partitioning (three disjoint seeds, kept separate):
    KDDTrain+ (125,973)
      -> paper split, RandomState 42, the committed random protocol
         paper_train (100,778)            paper_test (25,195)  [NEVER used for selection]
      -> selection split of paper_train, RandomState 1337
         sel_train (75,583)               sel_val (25,195)     [selection only]
    KDDTest+ (22,544)                                          [NEVER used for selection]

The MinMaxScaler for the selection phase is refitted on sel_train alone, so
sel_val leaks nothing into the selection models either.

Seeds: partition-draw seed 1337 (fixed), target-model / ablated-model training
seeds 0-4. JSMA is deterministic, so it takes no attack seed.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.review2_common import (  # noqa: E402
    N_SAMPLES, SEEDS, attack_sample, boot_ratio_ci, conditional_asr,
    feature_weights, full_classification_metrics, jsma_on, load_fullfeature,
    train_mlp, write_csv,
)

PARTITION_SEED = 1337
SHORTLIST_K = 3
TARGET_MODELS = [0, 1, 2]


def build_selection_partition(ds):
    """Replay the loader's random-split path, then split its training half."""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import MinMaxScaler
    from adversim.data.nslkdd import COLUMN_NAMES, CATEGORICAL_COLS

    raw = pd.read_csv(ROOT / "Datasets/archive/KDDTrain+.txt", header=None, names=COLUMN_NAMES)
    y_all = (raw["label"] != "normal").astype(np.int32).values
    enc = pd.get_dummies(raw.drop(columns=["difficulty", "label"]),
                         columns=CATEGORICAL_COLS, dtype=np.float32)
    assert list(enc.columns) == ds.feature_names, "feature order drift"

    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        enc.values, y_all, test_size=0.2, random_state=42, stratify=y_all)
    # confirm we reproduced the committed partition before splitting it further
    chk = MinMaxScaler().fit(X_tr_raw).transform(X_te_raw).astype(np.float32)
    assert np.allclose(chk, ds.X_test, atol=1e-6), "paper partition not reproduced"

    Xs_tr, Xs_va, ys_tr, ys_va = train_test_split(
        X_tr_raw, y_tr, test_size=0.25, random_state=PARTITION_SEED, stratify=y_tr)
    sc = MinMaxScaler().fit(Xs_tr)
    return (sc.transform(Xs_tr).astype(np.float32), ys_tr,
            sc.transform(Xs_va).astype(np.float32), ys_va)


def main() -> int:
    import torch
    torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 3)

    from adversim.data.nslkdd import NSLKDDDataset
    from adversim.gym_env.constraints import FeatureConstraints

    ds = NSLKDDDataset(split="random")
    ds.load_and_preprocess()
    names = ds.feature_names
    tier1 = list(ds.mutable_feature_names)

    Xs_tr, ys_tr, Xs_va, ys_va = build_selection_partition(ds)
    print(f"selection partition: sel_train {Xs_tr.shape}, sel_val {Xs_va.shape}", flush=True)
    X_sel_attack = attack_sample(Xs_va, ys_va, N_SAMPLES)

    # ---------------- Step 1: shortlist by perturbation mass on sel_val ----
    t0 = time.time()
    m0 = train_mlp(Xs_tr, ys_tr, seed=0)
    full_mask = ds.feature_mask
    cons = FeatureConstraints(mask=full_mask)
    X_adv = jsma_on(m0, cons, X_sel_attack)
    mut_idx = np.where(full_mask)[0]
    weights = feature_weights(X_sel_attack, X_adv, mut_idx, tier1)
    raw, cond, det = conditional_asr(m0, X_sel_attack, X_adv)
    print(f"Step 1: sel_train model JSMA on sel_val cond={cond:.4f} ({time.time()-t0:.0f}s)",
          flush=True)
    for w in weights[:6]:
        print(f"    {w['feature']:20s} mass={w['mass_fraction']:.5f}", flush=True)
    write_csv([{"phase": "shortlist", "partition": "sel_val", "model_seed": 0,
                "baseline_cond_asr": cond, "baseline_raw_asr": raw,
                "n_detected_pre_attack": det, **w} for w in weights],
              "b1_shortlist_weights.csv")
    shortlist = [w["feature"] for w in weights[:SHORTLIST_K]]
    print(f"Step 1 shortlist (top {SHORTLIST_K} by mass): {shortlist}", flush=True)

    sel_baseline = []
    for seed in SEEDS:
        m = train_mlp(Xs_tr, ys_tr, seed=seed)
        _, c, _ = conditional_asr(m, X_sel_attack, jsma_on(m, cons, X_sel_attack))
        sel_baseline.append(c * 100)
    sel_baseline = np.array(sel_baseline)
    print(f"Step 1b: sel_val 5-seed baseline cond ASR = {sel_baseline.mean():.2f} "
          f"+/- {sel_baseline.std(ddof=1):.2f}", flush=True)

    # ---------------- Steps 2-3: ablate and remeasure, on sel_val only -----
    def ablate_on_selection(drop: list[str]):
        drop_idx = [names.index(f) for f in drop]
        keep = [i for i in range(len(names)) if i not in drop_idx]
        kept_names = [names[i] for i in keep]
        red_mut = set(tier1) - set(drop)
        red_mask = np.array([n in red_mut for n in kept_names])
        c_red = FeatureConstraints(mask=red_mask)
        vals = []
        for seed in SEEDS:
            m = train_mlp(Xs_tr[:, keep], ys_tr, seed=seed)
            Xa = X_sel_attack[:, keep]
            _, c, _ = conditional_asr(m, Xa, jsma_on(m, c_red, Xa))
            vals.append(c * 100)
        return np.array(vals)

    sel_rows = []
    candidates = [[f] for f in shortlist]
    candidates += [[shortlist[i], shortlist[j]]
                   for i in range(len(shortlist)) for j in range(i + 1, len(shortlist))]
    for drop in candidates:
        t0 = time.time()
        vals = ablate_on_selection(drop)
        red = sel_baseline.mean() / vals.mean() if vals.mean() else np.inf
        sel_rows.append({
            "phase": "selection (sel_val only)", "dropped": "+".join(drop),
            "n_dropped": len(drop), "baseline_mean_pct": sel_baseline.mean(),
            "ablated_mean_pct": vals.mean(), "ablated_sd_pp": vals.std(ddof=1),
            "reduction_x": red, "per_seed_pct": ";".join(f"{v:.4f}" for v in vals),
            "secs": round(time.time() - t0, 1),
        })
        print(f"  selection: drop {'+'.join(drop):38s} cond={vals.mean():7.3f}% "
              f"reduction={red:9.2f}x ({time.time()-t0:.0f}s)", flush=True)
        write_csv(sel_rows, "b1_selection_phase.csv")

    pairs_only = [r for r in sel_rows if r["n_dropped"] == 2]
    best = max(pairs_only, key=lambda r: r["reduction_x"])
    chosen = best["dropped"].split("+")
    paper_pair = {"num_root", "num_access_files"}
    print(f"\nStep 4: selection picks {chosen}; paper's pair is "
          f"{sorted(paper_pair)}; same pair = {set(chosen) == paper_pair}", flush=True)

    # ---------------- Step 5: evaluate on untouched data ----------------
    eval_rows, acc_rows = [], []
    for split in ["random", "official"]:
        d = NSLKDDDataset(split=split)
        d.load_and_preprocess()
        nm = d.feature_names
        drop_idx = [nm.index(f) for f in chosen]
        keep = [i for i in range(len(nm)) if i not in drop_idx]
        kept_names = [nm[i] for i in keep]
        red_mut = set(d.mutable_feature_names) - set(chosen)
        red_mask = np.array([n in red_mut for n in kept_names])
        c_red = FeatureConstraints(mask=red_mask)
        X_at_full = attack_sample(d.X_test, d.y_test, N_SAMPLES)
        X_at = X_at_full[:, keep]

        abl = []
        for seed in SEEDS:
            t0 = time.time()
            m = train_mlp(d.X_train[:, keep], d.y_train, seed=seed)
            m.save(ROOT / f"models/saved/mlp_nslkdd_{split}_b1heldout_seed{seed}.pt")
            r, c, det = conditional_asr(m, X_at, jsma_on(m, c_red, X_at))
            abl.append(c * 100)
            met = full_classification_metrics(d.y_test, m.predict(d.X_test[:, keep]))
            acc_rows.append({"phase": "b1 held-out pair", "pair": "+".join(chosen),
                             "split": split, "seed": seed, **met})
            eval_rows.append({"phase": "evaluation (untouched)", "pair": "+".join(chosen),
                              "protocol": split, "ablated_seed": seed,
                              "asr_raw": r, "asr_conditional": c,
                              "n_detected_pre_attack": det, "secs": round(time.time()-t0, 1)})
            print(f"  eval {split:9s} seed={seed} cond={c*100:7.4f}% "
                  f"acc={met['accuracy']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        write_csv(eval_rows, "b1_evaluation_per_seed.csv")
        write_csv(acc_rows, "b1_evaluation_accuracy.csv")

    # ---------------- Step 6: reductions against re-derived baselines ------
    rng = np.random.default_rng(20261117)
    ffe = pd.read_csv(ROOT / "results/review2/ENVCHECK_fullfeature_seedmatched_jsma.csv")
    summ = []
    ev = pd.DataFrame(eval_rows)
    for split in ["random", "official"]:
        abl = ev[ev.protocol == split].sort_values("ablated_seed").asr_conditional.values * 100
        base5 = ffe[ffe.split == split].sort_values("seed").asr_conditional.values * 100
        p, lo, hi, inf = boot_ratio_ci(base5, abl, rng)
        summ.append({"comparison": "b1 held-out pair vs 5-seed baseline", "protocol": split,
                     "pair": "+".join(chosen), "baseline_kind": "5-seed re-derived",
                     "baseline_mean_pct": base5.mean(), "ablated_mean_pct": abl.mean(),
                     "ablated_sd_pp": abl.std(ddof=1), "point_reduction_x": p,
                     "boot_lo_x": lo, "boot_hi_x": hi, "share_infinite": inf})
        for tm in TARGET_MODELS:
            b1 = ffe[(ffe.split == split) & (ffe.seed == tm)].asr_conditional.values * 100
            p1, lo1, hi1, inf1 = boot_ratio_ci(b1, abl, rng)
            summ.append({"comparison": f"b1 held-out pair vs target model {tm}",
                         "protocol": split, "pair": "+".join(chosen),
                         "baseline_kind": "single run (as the paper defines it)",
                         "baseline_mean_pct": float(b1[0]), "ablated_mean_pct": abl.mean(),
                         "ablated_sd_pp": abl.std(ddof=1), "point_reduction_x": p1,
                         "boot_lo_x": lo1, "boot_hi_x": hi1, "share_infinite": inf1})
    write_csv(summ, "b1_reduction_summary.csv")
    write_csv([{"selected_pair": "+".join(chosen),
                "paper_pair": "num_root+num_access_files",
                "same_pair_selected": set(chosen) == paper_pair,
                "shortlist": ";".join(shortlist),
                "selection_partition_seed": PARTITION_SEED,
                "sel_train_rows": len(Xs_tr), "sel_val_rows": len(Xs_va)}],
              "b1_selection_outcome.csv")
    print("\nB1 done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
