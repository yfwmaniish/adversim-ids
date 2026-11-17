"""B2: hardening restricted to non-content (transport-property) features.

The committed hardening result removes `num_root` and `num_access_files`,
which are host-content features recorded by the audit subsystem rather than
properties of the packet stream. A reviewer can reasonably object that such
features are an artefact of KDD-era data collection and that the result would
not transfer to a modern flow-based sensor.

This script repeats the same shortlist / single-ablation / pair-ablation
procedure with the candidate pool restricted to the six transport-property
Tier 1 features: duration, src_bytes, dst_bytes, land, wrong_fragment, urgent.

The honest outcome may be a small effect. It is reported either way.

Seeds: ablated-model training seeds 0-4. JSMA is deterministic and takes no
attack seed. Baseline is the re-derived 5-seed full-feature run in
results/review2/ENVCHECK_fullfeature_seedmatched_jsma.csv.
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

TRANSPORT = ["duration", "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent"]
N_PAIRS = 3
TARGET_MODEL_SEED = 0


def main() -> int:
    # argv: [protocol ("random"|"official"|"both")] [n_threads]
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    import torch
    torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    protocols = ["random", "official"] if which == "both" else [which]
    tag = "" if which == "both" else f"_{which}"

    from adversim.data.nslkdd import NSLKDDDataset
    from adversim.gym_env.constraints import FeatureConstraints
    from scipy.stats import mannwhitneyu, ttest_ind

    ffe = pd.read_csv(ROOT / "results/review2/ENVCHECK_fullfeature_seedmatched_jsma.csv")
    rng = np.random.default_rng(20261117)
    mass_rows, abl_rows, acc_rows = [], [], []

    for split in protocols:
        ds = NSLKDDDataset(split=split)
        ds.load_and_preprocess()
        names = ds.feature_names
        tier1 = list(ds.mutable_feature_names)
        mask = ds.feature_mask
        X_attack = attack_sample(ds.X_test, ds.y_test, N_SAMPLES)
        cons = FeatureConstraints(mask=mask)
        base_model = load_fullfeature(split, TARGET_MODEL_SEED, ds.n_features)

        # ---- shortlist: JSMA mass, restricted to the transport pool ----
        X_adv = jsma_on(base_model, cons, X_attack)
        w = feature_weights(X_attack, X_adv, np.where(mask)[0], tier1)
        wmap = {r["feature"]: r for r in w}
        pool = sorted(TRANSPORT, key=lambda f: -wmap[f]["mass_fraction"])
        total_transport_mass = sum(wmap[f]["mass_fraction"] for f in TRANSPORT)
        for f in pool:
            mass_rows.append({"protocol": split, "feature": f,
                              "mass_fraction_of_all_tier1": wmap[f]["mass_fraction"],
                              "mean_abs_delta": wmap[f]["mean_abs_delta"],
                              "share_of_transport_mass": (wmap[f]["mass_fraction"]
                                                          / total_transport_mass
                                                          if total_transport_mass else 0.0)})
        print(f"[{split}] transport-pool mass order: {pool}", flush=True)
        print(f"[{split}] transport features carry {100*total_transport_mass:.2f}% of all "
              f"Tier-1 JSMA perturbation mass", flush=True)

        def ablate(drop: list[str]):
            drop_idx = [names.index(f) for f in drop]
            keep = [i for i in range(len(names)) if i not in drop_idx]
            kept = [names[i] for i in keep]
            red_mut = set(tier1) - set(drop)
            red_mask = np.array([n in red_mut for n in kept])
            c_red = FeatureConstraints(mask=red_mask)
            Xa = X_attack[:, keep]
            vals, accs = [], []
            for seed in SEEDS:
                m = train_mlp(ds.X_train[:, keep], ds.y_train, seed=seed)
                _, c, _ = conditional_asr(m, Xa, jsma_on(m, c_red, Xa))
                vals.append(c * 100)
                met = full_classification_metrics(ds.y_test, m.predict(ds.X_test[:, keep]))
                accs.append(met)
            return np.array(vals), accs

        base5 = ffe[ffe.split == split].sort_values("seed").asr_conditional.values * 100

        def record(drop, vals, accs, phase):
            p, lo, hi, inf = boot_ratio_ci(base5, vals, rng)
            _, pw = ttest_ind(vals, base5, equal_var=False)
            _, pm = mannwhitneyu(vals, base5, alternative="two-sided")
            abl_rows.append({
                "protocol": split, "phase": phase, "dropped": "+".join(drop),
                "n_dropped": len(drop), "baseline_mean_pct": base5.mean(),
                "baseline_sd_pp": base5.std(ddof=1), "ablated_mean_pct": vals.mean(),
                "ablated_sd_pp": vals.std(ddof=1), "point_reduction_x": p,
                "boot_lo_x": lo, "boot_hi_x": hi, "share_infinite": inf,
                "welch_p": float(pw), "mwu_p": float(pm),
                "per_seed_pct": ";".join(f"{v:.4f}" for v in vals),
            })
            for seed, met in zip(SEEDS, accs):
                acc_rows.append({"protocol": split, "dropped": "+".join(drop),
                                 "seed": seed, **met})
            print(f"  [{split}] drop {'+'.join(drop):34s} cond={vals.mean():7.3f}% "
                  f"reduction={p:7.2f}x [{lo:.2f}, {hi:.2f}] welch_p={pw:.4f}", flush=True)
            write_csv(abl_rows, f"b2_noncontent_ablations{tag}.csv")
            write_csv(acc_rows, f"b2_noncontent_accuracy{tag}.csv")

        # ---- single ablations: all six, not just the shortlist ----
        singles = {}
        for f in pool:
            t0 = time.time()
            vals, accs = ablate([f])
            singles[f] = vals
            record([f], vals, accs, "single")

        # ---- pair ablations: the three best singles by measured reduction ----
        order = sorted(pool, key=lambda f: -(base5.mean() / singles[f].mean()
                                             if singles[f].mean() else np.inf))
        top = order[:N_PAIRS]
        print(f"[{split}] best singles by measured reduction: {top}", flush=True)
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                vals, accs = ablate([top[i], top[j]])
                record([top[i], top[j]], vals, accs, "pair")

    write_csv(mass_rows, f"b2_noncontent_mass{tag}.csv")
    write_csv(abl_rows, f"b2_noncontent_ablations{tag}.csv")
    write_csv(acc_rows, f"b2_noncontent_accuracy{tag}.csv")
    print("B2 done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
