"""Round 3, C3: feature hardening on CICIDS2017, MLP target, selection done
properly from the start.

Phases (argv[1]):
  labels    recover the test-fold multi-class labels and cache them
  select    the whole selection, inside sel_train/sel_val only
  evaluate  the chosen pair on the untouched test fold, 10 vs 10 seeds
  control   20 randomly chosen Tier 1 pairs, the reference distribution

Selection never touches the test fold. KDDTrain-equivalent (ds.X_train) is
split 75/25 into sel_train and sel_val at seed 1337, and the scaler is refitted
on sel_train alone. Refitting is done by applying a fresh MinMaxScaler to the
ALREADY-SCALED sel_train values, which is mathematically identical to refitting
on the raw values: the original scaling is affine per feature, so composing the
two affine maps gives exactly (raw - min_sel) / (max_sel - min_sel). This
avoids re-deriving the CICIDS scaler while being leak-free by construction.

Per PLAN.md the evaluation arms use 10 training seeds; the selection phase and
the exploratory random-pair control use 5, which the plan permits because
neither is decision-bearing.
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
    BOOTSTRAP_SEED, N_BOOT, N_SAMPLES, OUT, SEEDS, attack_sample,
    boot_ratio_ci, cliffs_delta, conditional_asr, feature_weights, fpr,
    full_classification_metrics, jsma_on, load_dataset, quiet, read_results_csv,
    set_all_seeds, tier_pools_for, train_mlp, write_csv,
)

PARTITION_SEED = 1337
SELECT_SEEDS = list(range(5))
CONTROL_SEEDS = list(range(5))
N_SHORTLIST = 6
N_CONTROL_PAIRS = 20
CKPT = ROOT / "models/saved"
LABEL_CACHE = ROOT / "data/processed/cicids2017_corrected/test_labels.npy"


# --------------------------------------------------------------------------
def recover_test_labels(ds):
    """Recover the multi-class label of every test-fold row.

    The loader keeps only the binary label, so the attack class is replayed
    from the raw CSVs by reproducing the loader's own row filtering and split
    exactly, then VERIFIED by checking that the binarised recovered labels
    reproduce ds.y_test element for element. Nothing is guessed.
    """
    if LABEL_CACHE.exists():
        lab = np.load(LABEL_CACHE, allow_pickle=True)
        if len(lab) == len(ds.y_test):
            return lab

    from sklearn.model_selection import train_test_split
    from adversim.data.cicids2017_corrected import IDENTIFIER_COLS, LABEL_COLS

    # Same file order as the loader's _discover_csvs: sorted(rglob("*.csv")).
    # Read in chunks and keep only the label and a per-row NaN flag, so this
    # never holds the 2.1M x 91 frame in memory alongside the running jobs.
    csvs = sorted((ROOT / "Datasets/cicids2017_improved").rglob("*.csv"))
    lab_parts, valid_parts = [], []
    for path in csvs:
        for chunk in pd.read_csv(path, low_memory=False, chunksize=250_000):
            chunk.columns = chunk.columns.str.strip()
            label_col = next(c for c in LABEL_COLS if c in chunk.columns)
            lab_parts.append(chunk[label_col].astype(str).str.strip().values)
            feats = chunk.drop(columns=[c for c in chunk.columns
                                        if c in IDENTIFIER_COLS or c in LABEL_COLS])
            # inf -> column finite max does not change NaN-ness, so the
            # loader's valid_mask can be reproduced from isna alone.
            valid_parts.append(~feats.isna().any(axis=1).values)
    labels = np.concatenate(lab_parts)
    valid = np.concatenate(valid_parts)
    del lab_parts, valid_parts
    y_all = (pd.Series(labels).str.upper() != "BENIGN").astype(np.int32).values
    labels = labels[valid]
    y_all = y_all[valid]

    idx = np.arange(len(y_all))
    _, idx_test = train_test_split(idx, test_size=0.2, random_state=42,
                                   stratify=y_all)
    lab_test = labels[idx_test]
    y_rec = (pd.Series(lab_test).str.upper() != "BENIGN").astype(np.int32).values
    assert len(y_rec) == len(ds.y_test), (
        f"recovered {len(y_rec)} test rows, loader has {len(ds.y_test)}")
    assert (y_rec == ds.y_test).all(), (
        "recovered test-fold labels do not reproduce the loader's y_test; "
        "the split replay is wrong, refusing to use these labels")
    LABEL_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.save(LABEL_CACHE, lab_test)
    print(f"  recovered and verified {len(lab_test)} test-fold labels", flush=True)
    return lab_test


def wilson(k, n, alpha=0.05):
    from scipy.stats import norm
    if n == 0:
        return float("nan"), float("nan")
    z = float(norm.ppf(1 - alpha / 2))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = (z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d
    return max(0.0, c - h), min(1.0, c + h)


def selection_partition(ds):
    """75/25 stratified split of the training partition, seed 1337, with the
    scaler refitted on sel_train alone (see module docstring)."""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import MinMaxScaler
    Xtr, Xva, ytr, yva = train_test_split(
        ds.X_train, ds.y_train, test_size=0.25,
        random_state=PARTITION_SEED, stratify=ds.y_train)
    sc = MinMaxScaler().fit(Xtr)
    return (sc.transform(Xtr).astype(np.float32),
            sc.transform(Xva).astype(np.float32), ytr, yva)


def ablate_indices(names, drop):
    drop_idx = [names.index(f) for f in drop]
    return [i for i in range(len(names)) if i not in drop_idx]


def main() -> int:
    phase = sys.argv[1]
    n_threads = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    import torch
    torch.set_num_threads(n_threads)

    from adversim.gym_env.constraints import FeatureConstraints

    ds = load_dataset("cicids")
    names = ds.feature_names
    pools = tier_pools_for("cicids", names)
    tier1 = pools[1]
    rng = np.random.default_rng(BOOTSTRAP_SEED)

    # ---------------------------------------------------------------- labels
    if phase == "labels":
        recover_test_labels(ds)
        print("C3 labels done", flush=True)
        return 0

    # ---------------------------------------------------------------- select
    if phase == "select":
        Xtr, Xva, ytr, yva = selection_partition(ds)
        print(f"[C3/select] sel_train {Xtr.shape} sel_val {Xva.shape}", flush=True)
        Xa = attack_sample(Xva, yva, N_SAMPLES)
        mask = ds.feature_mask
        cons = FeatureConstraints(mask=mask)

        # ---------------------------------------------------- resume support
        # A select phase can be interrupted (it was, by a session teardown,
        # after six singles and one pair). Everything it computes is
        # deterministic given a seed: selection_partition fixes the split at
        # PARTITION_SEED, train_mlp seeds torch per model, and JSMA takes no
        # attack seed. A row reused from disk is therefore identical to what
        # recomputing it would produce, which is why this is a resume and not
        # an approximation. Without it, restarting discards every measured
        # ablation and recomputes forty CICIDS MLP trainings.
        sel_csv = OUT / "c3_selection_phase.csv"
        sl_csv = OUT / "c3_shortlist_weights.csv"
        prev = read_results_csv(sel_csv) if sel_csv.exists() else None
        rows = prev.to_dict("records") if prev is not None and len(prev) else []
        done = {str(r["dropped"]): r for r in rows}
        shortlist, base = None, None
        if rows and sl_csv.exists():
            shortlist = read_results_csv(sl_csv).feature.tolist()[:N_SHORTLIST]
            # The baseline mean is all abl() consumes; it was written by the
            # same run that produced these rows, off the same partition and the
            # same five training seeds.
            base = np.array([float(rows[0]["sel_val_baseline_pct"])])
            print(f"[C3/select] resuming: {len(rows)} ablation(s) on disk, "
                  f"shortlist and sel_val baseline {base.mean():.3f}% reused",
                  flush=True)

        base_vals = []
        for seed in (SELECT_SEEDS if base is None else []):
            m = train_mlp(Xtr, ytr, seed=seed)
            _, c, _ = conditional_asr(m, Xa, jsma_on(m, cons, Xa))
            base_vals.append(100 * c)
            if seed == 0:
                w = feature_weights(Xa, jsma_on(m, cons, Xa),
                                    np.where(mask)[0], tier1)
                wrows = sorted(w, key=lambda r: -r["mass_fraction"])
                write_csv([{"phase": "shortlist", "partition": "sel_val", **r}
                           for r in wrows], "c3_shortlist_weights.csv")
                shortlist = [r["feature"] for r in wrows[:N_SHORTLIST]]
                print(f"[C3/select] shortlist: {shortlist}", flush=True)
            print(f"  [select] baseline seed={seed} cond={100*c:.3f}%", flush=True)
        if base is None:
            base = np.array(base_vals)
            print(f"[C3/select] sel_val baseline {base.mean():.3f}% "
                  f"+/- {base.std(ddof=1):.3f}", flush=True)

        def abl(drop, kind):
            key = "+".join(drop)
            if key in done:
                r = done[key]
                vals = np.array([float(x) for x in
                                 str(r["per_seed_pct"]).split(";")])
                print(f"  [select] drop {key:42s} cond={vals.mean():7.3f}%  "
                      f"red={float(r['reduction_x']):8.2f}x  (reused from disk)",
                      flush=True)
                return vals
            keep = ablate_indices(names, drop)
            kept = [names[i] for i in keep]
            red = np.array([n in (set(tier1) - set(drop)) for n in kept])
            c_red = FeatureConstraints(mask=red)
            Xa_r = Xa[:, keep]
            vals = []
            for seed in SELECT_SEEDS:
                m = train_mlp(Xtr[:, keep], ytr, seed=seed)
                _, c, _ = conditional_asr(m, Xa_r, jsma_on(m, c_red, Xa_r))
                vals.append(100 * c)
            vals = np.array(vals)
            red_x = base.mean() / vals.mean() if vals.mean() else np.inf
            rows.append({"phase": kind, "dropped": "+".join(drop),
                         "n_dropped": len(drop),
                         "sel_val_baseline_pct": base.mean(),
                         "sel_val_ablated_pct": vals.mean(),
                         "sd_pp": vals.std(ddof=1), "reduction_x": red_x,
                         "per_seed_pct": ";".join(f"{v:.4f}" for v in vals)})
            done[key] = rows[-1]
            write_csv(rows, "c3_selection_phase.csv")
            print(f"  [select] drop {'+'.join(drop):42s} "
                  f"cond={vals.mean():7.3f}%  red={red_x:8.2f}x", flush=True)
            return vals

        singles = {f: abl([f], "single") for f in shortlist}
        order = sorted(shortlist, key=lambda f: -(base.mean() / singles[f].mean()
                                                  if singles[f].mean() else np.inf))
        top = order[:4]
        print(f"[C3/select] best singles by measured reduction: {top}", flush=True)
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                abl([top[i], top[j]], "pair")

        pairs = [r for r in rows if r["n_dropped"] == 2]
        best = max(pairs, key=lambda r: r["reduction_x"])
        chosen = best["dropped"].split("+")
        write_csv([{"chosen_pair": "+".join(chosen), "shortlist": ";".join(shortlist),
                    "partition_seed": PARTITION_SEED,
                    "sel_train_rows": len(Xtr), "sel_val_rows": len(Xva),
                    "n_select_seeds": len(SELECT_SEEDS),
                    "sel_val_reduction_x": best["reduction_x"]}],
                  "c3_selection_outcome.csv")
        print(f"[C3/select] chosen pair: {chosen}", flush=True)
        print("C3 select done", flush=True)
        return 0

    # ------------------------------------------------------- evaluate/control
    out = read_results_csv(OUT / "c3_selection_outcome.csv")
    chosen = out.chosen_pair.iloc[0].split("+")
    X_attack = attack_sample(ds.X_test, ds.y_test, N_SAMPLES)
    mask = ds.feature_mask

    def arm(drop, seeds, tag):
        keep = ablate_indices(names, drop)
        kept = [names[i] for i in keep]
        red = np.array([n in (set(tier1) - set(drop)) for n in kept])
        c_red = FeatureConstraints(mask=red)
        Xa_r = X_attack[:, keep]
        res = []
        for seed in seeds:
            t0 = time.time()
            # The full-feature baseline arm is exactly C1's target models:
            # same data, same architecture, same seeds. Reuse them rather than
            # retraining ten identical models.
            ck = (CKPT / f"r3_mlp_cicids_seed{seed}.pt" if not drop
                  else CKPT / f"r3_mlp_cicids_{tag}_seed{seed}.pt")
            if ck.exists():
                from adversim.models.mlp import MLPIDS
                m = MLPIDS(n_features=len(keep))
                m.load(ck)
            else:
                m = train_mlp(ds.X_train[:, keep], ds.y_train, seed=seed)
                m.save(ck)
            _, c, det = conditional_asr(m, Xa_r, jsma_on(m, c_red, Xa_r))
            pred = m.predict(ds.X_test[:, keep])
            met = full_classification_metrics(ds.y_test, pred)
            res.append({"seed": seed, "cond_pct": 100 * c,
                        "n_successes": int(round(c * det)),
                        "n_detected_pre_attack": det,
                        **met, "fpr": fpr(ds.y_test, pred),
                        "secs": round(time.time() - t0, 1),
                        "_pred": pred})
            print(f"  [{tag}] seed={seed} cond={100*c:7.4f}% "
                  f"({int(round(c*det))}/{det} evasions) acc={met['accuracy']:.5f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        return res

    if phase == "evaluate":
        lab = recover_test_labels(ds)
        base = arm([], SEEDS, "fullfeature")
        abl = arm(chosen, SEEDS, "pairC3")

        b = np.array([r["cond_pct"] for r in base])
        a = np.array([r["cond_pct"] for r in abl])
        from scipy.stats import mannwhitneyu, ttest_ind
        p_t = float(ttest_ind(a, b, equal_var=False).pvalue)
        p_u = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
        pt, lo, hi, inf = boot_ratio_ci(b, a, rng)
        write_csv([{
            "setting": "CICIDS2017 MLP", "pair": "+".join(chosen),
            "n_seeds_per_arm": len(SEEDS),
            "baseline_mean_pct": b.mean(), "baseline_sd_pp": b.std(ddof=1),
            "ablated_mean_pct": a.mean(), "ablated_sd_pp": a.std(ddof=1),
            "baseline_total_evasions": sum(r["n_successes"] for r in base),
            "ablated_total_evasions": sum(r["n_successes"] for r in abl),
            "ablated_evasions_per_seed": ";".join(str(r["n_successes"]) for r in abl),
            "point_reduction_x": pt, "boot_lo_x": lo, "boot_hi_x": hi,
            "share_infinite": inf,
            "welch_p": p_t, "mwu_p": p_u, "cliffs_delta": cliffs_delta(a, b),
            "delta_accuracy": np.mean([r["accuracy"] for r in abl])
                              - np.mean([r["accuracy"] for r in base]),
            "delta_f1": np.mean([r["f1"] for r in abl])
                        - np.mean([r["f1"] for r in base]),
            "delta_fpr": np.mean([r["fpr"] for r in abl])
                         - np.mean([r["fpr"] for r in base]),
            "B1_lower_bound_above_3": bool(lo > 3),
            "B3_cost_under_0p01": bool(
                abs(np.mean([r["accuracy"] for r in abl])
                    - np.mean([r["accuracy"] for r in base])) < 0.01
                and abs(np.mean([r["f1"] for r in abl])
                        - np.mean([r["f1"] for r in base])) < 0.01),
        }], "c3_reduction.csv")
        write_csv([{k: v for k, v in r.items() if k != "_pred"} | {"arm": nm}
                   for nm, rs in (("baseline", base), ("ablated", abl)) for r in rs],
                  "c3_per_seed.csv")

        # ---- per-class recall with Wilson intervals ----
        crows = []
        for nm, rs in (("baseline", base), ("ablated", abl)):
            for cls in sorted(set(lab)):
                sel = lab == cls
                n = int(sel.sum())
                if cls.upper() == "BENIGN":
                    ks = [int(((r["_pred"] == 1) & sel).sum()) for r in rs]
                    metric = "false positive rate"
                else:
                    ks = [int(((r["_pred"] == 1) & sel).sum()) for r in rs]
                    metric = "recall"
                kmean = float(np.mean(ks))
                lo_w, hi_w = wilson(int(round(kmean)), n)
                crows.append({
                    "arm": nm, "label": cls, "metric": metric, "n_test_flows": n,
                    "mean_detected": kmean, "mean_pct": 100 * kmean / n if n else np.nan,
                    "wilson_lo_pct": 100 * lo_w, "wilson_hi_pct": 100 * hi_w,
                    "wilson_width_pp": 100 * (hi_w - lo_w),
                    "under_100_test_flows": n < 100,
                    "per_seed_detected": ";".join(str(k) for k in ks),
                })
        write_csv(crows, "c3_per_class_recall.csv")
        print("C3 evaluate done", flush=True)
        return 0

    if phase == "control":
        rs = np.random.RandomState(20261118)
        allp = [(tier1[i], tier1[j]) for i in range(len(tier1))
                for j in range(i + 1, len(tier1))]
        pick = rs.choice(len(allp), size=N_CONTROL_PAIRS, replace=False)
        chosen_set = set(chosen)
        base = read_results_csv(OUT / "c3_per_seed.csv")
        b = base[base.arm == "baseline"].cond_pct.values
        rows = []
        for n, k in enumerate(pick):
            pair = list(allp[k])
            res = arm(pair, CONTROL_SEEDS, f"ctrl{n}")
            a = np.array([r["cond_pct"] for r in res])
            pt, lo, hi, inf = boot_ratio_ci(b, a, rng)
            rows.append({"control_index": n, "pair": "+".join(pair),
                         "is_chosen_pair": set(pair) == chosen_set,
                         "n_seeds": len(CONTROL_SEEDS),
                         "ablated_mean_pct": a.mean(), "sd_pp": a.std(ddof=1),
                         "point_reduction_x": pt, "boot_lo_x": lo,
                         "boot_hi_x": hi, "share_infinite": inf})
            write_csv(rows, "c3_random_pair_control.csv")
        print("C3 control done", flush=True)
        return 0

    raise ValueError(f"unknown phase {phase!r}")


if __name__ == "__main__":
    sys.exit(main())
