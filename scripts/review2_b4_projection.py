"""B4 steps 2 and 3: realisability projection.

Step 1 (feature-domain classification) is in scripts/review2_part_b_static.py.
This script takes the adversarial examples each attack actually produces under
the standard Tier-1 mask, inverse-scales them, measures how many violate the
binary or integer domain of the feature they moved, projects them back onto
valid values (binary snapped to 0 or 1, integer rounded), and re-measures
conditional ASR.

This tightens the upper bound on attack success. It does not claim full
traffic realisability: it only enforces that each individual feature holds a
value its own column can actually take.

Seeds: FGSM, PGD and JSMA are deterministic given a fixed model and sample set
and run once. NES and ZOO run with attack seeds 0-4 against the single fixed
target checkpoint.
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
    N_SAMPLES, SEEDS, attack_sample, conditional_asr, fitted_scaler,
    load_fullfeature, quiet, set_all_seeds, write_csv,
)

INT_TOL = 1e-6
TARGET_MODEL_SEED = 0


def project(X_scaled, X_orig_scaled, scaler, domains, mask):
    """Snap binary features to {0,1} and round integer features, in RAW space,
    then map back to scaled space, clip to [0,1], and restore immutable
    features to their exact originals (the pipeline's own invariant)."""
    lo = scaler.data_min_
    span = scaler.data_max_ - scaler.data_min_
    safe = np.where(span == 0, 1.0, span)

    raw = X_scaled * safe + lo
    raw_proj = raw.copy()
    for j, dom in enumerate(domains):
        if not mask[j]:
            continue
        if dom == "binary":
            raw_proj[:, j] = np.clip(np.round(raw[:, j]), 0.0, 1.0)
        elif dom == "integer":
            raw_proj[:, j] = np.round(raw[:, j])
    out = (raw_proj - lo) / safe
    out = np.clip(out, 0.0, 1.0)
    out = np.where(mask, out, X_orig_scaled)
    return out.astype(np.float32), raw, raw_proj


def violations(raw, X_scaled, X_orig_scaled, domains, mask):
    """Count feature-cells that were actually moved AND hold an invalid value."""
    moved = (np.abs(X_scaled - X_orig_scaled) > 1e-9) & mask[None, :]
    bad = np.zeros_like(moved)
    for j, dom in enumerate(domains):
        if not mask[j]:
            continue
        col = raw[:, j]
        if dom == "binary":
            bad[:, j] = np.abs(col - np.round(col)) > INT_TOL
            bad[:, j] |= (np.round(col) < -INT_TOL) | (np.round(col) > 1 + INT_TOL)
        elif dom == "integer":
            bad[:, j] = np.abs(col - np.round(col)) > INT_TOL
    bad &= moved
    return moved, bad


def main() -> int:
    split = sys.argv[1]
    import torch
    torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 3)

    from adversim.data.nslkdd import NSLKDDDataset
    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.attacks.fgsm import FGSMAttack
    from adversim.attacks.pgd import PGDAttack
    from adversim.attacks.jsma import JSMAAttack
    from adversim.attacks.zoo import ZOOAttack
    from adversim.attacks.nes import NESAttack

    ds = NSLKDDDataset(split=split)
    ds.load_and_preprocess()
    scaler = fitted_scaler(ds, split)
    print(f"[{split}] scaler reconstruction verified", flush=True)

    dom_df = pd.read_csv(ROOT / "results/review2/b4_feature_domains.csv")
    assert list(dom_df.feature) == ds.feature_names
    domains = list(dom_df.domain)
    mask = ds.feature_mask
    X_attack = attack_sample(ds.X_test, ds.y_test, N_SAMPLES)
    cons = FeatureConstraints(mask=mask)
    model = load_fullfeature(split, TARGET_MODEL_SEED, ds.n_features)

    rows, feat_rows = [], []

    def handle(attack, seed, X_adv, elapsed):
        raw_before, cond_before, det = conditional_asr(model, X_attack, X_adv)
        X_proj, raw, raw_proj = project(X_adv, X_attack, scaler, domains, mask)
        moved, bad = violations(raw, X_adv, X_attack, domains, mask)
        raw_after, cond_after, _ = conditional_asr(model, X_attack, X_proj)
        # how far did projection move the example back
        shift = np.abs(X_proj - X_adv).max(axis=1)
        rows.append({
            "protocol": split, "attack": attack, "attack_seed": seed,
            "n": len(X_attack), "n_detected_pre_attack": det,
            "asr_raw_before": raw_before, "asr_cond_before": cond_before,
            "asr_raw_after": raw_after, "asr_cond_after": cond_after,
            "cond_abs_drop_pp": 100 * (cond_before - cond_after),
            "cond_rel_retained": (cond_after / cond_before) if cond_before else np.nan,
            "pct_examples_violating": 100 * float((bad.any(axis=1)).mean()),
            "n_cells_moved": int(moved.sum()), "n_cells_violating": int(bad.sum()),
            "pct_moved_cells_violating": (100 * bad.sum() / moved.sum()) if moved.sum() else 0.0,
            "mean_features_moved": float(moved.sum(axis=1).mean()),
            "max_projection_shift_scaled": float(shift.max()),
            "secs": round(elapsed, 1),
        })
        for j, name in enumerate(ds.feature_names):
            if not mask[j] or moved[:, j].sum() == 0:
                continue
            feat_rows.append({
                "protocol": split, "attack": attack, "attack_seed": seed,
                "feature": name, "domain": domains[j],
                "n_moved": int(moved[:, j].sum()),
                "n_violating": int(bad[:, j].sum()),
                "pct_violating": 100 * float(bad[:, j].sum() / moved[:, j].sum()),
            })
        print(f"  [{split}] {attack:6s} seed={seed} cond {100*cond_before:6.2f}% -> "
              f"{100*cond_after:6.2f}%  violating {rows[-1]['pct_examples_violating']:5.1f}% "
              f"of examples ({elapsed:.0f}s)", flush=True)
        write_csv(rows, f"b4_projection_{split}.csv")
        write_csv(feat_rows, f"b4_projection_per_feature_{split}.csv")

    for name, mk in [("fgsm", lambda: FGSMAttack(model, cons, eps=0.1)),
                     ("pgd", lambda: PGDAttack(model, cons, eps=0.1, eps_step=0.01, max_iter=100)),
                     ("jsma", lambda: JSMAAttack(model, cons, theta=0.1, gamma=1.0))]:
        t0 = time.time()
        with quiet():
            X_adv = mk().generate(X_attack)
        handle(name, "det", X_adv, time.time() - t0)
        write_csv(rows, f"b4_projection_{split}.csv")

    for seed in SEEDS:
        t0 = time.time()
        set_all_seeds(seed)
        with quiet():
            X_adv = NESAttack(model, cons, sigma=0.01, iterations=200).generate(X_attack)
        handle("nes", seed, X_adv, time.time() - t0)
        write_csv(rows, f"b4_projection_{split}.csv")

    for seed in SEEDS:
        t0 = time.time()
        set_all_seeds(seed)
        with quiet():
            X_adv = ZOOAttack(model, cons, max_iter=50, nb_parallel=1).generate(X_attack)
        handle("zoo", seed, X_adv, time.time() - t0)
        write_csv(rows, f"b4_projection_{split}.csv")

    write_csv(rows, f"b4_projection_{split}.csv")
    write_csv(feat_rows, f"b4_projection_per_feature_{split}.csv")
    print(f"[{split}] B4 done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
