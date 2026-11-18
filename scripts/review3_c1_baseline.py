"""Round 3, C1: the baseline target-model distribution on this machine.

Trains 10 MLP and 10 Random Forest target models per dataset and records, per
model: test accuracy, precision, recall, F1, FPR, the zero-perturbation floor,
and conditional ASR under the standard mutable set for JSMA (MLP only, it needs
gradients) and NES (both).

This is the reference distribution every later part compares against. Because
round 2 established that committed checkpoints do not reproduce across
machines, nothing here is compared to a committed single checkpoint.

Seeds, kept separate as PLAN.md requires:
  - target-model training seed: 0 to 9, the quantity whose spread is measured
  - attack seed: FIXED at 0 for NES, so that the spread reported here is
    model-to-model only and not contaminated by attack randomness
  - JSMA, FGSM and PGD are deterministic given a fixed model and sample set

Checkpoints its CSV after every model, so a partial run is usable.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.review3_common import (  # noqa: E402
    N_SAMPLES, SEEDS, attack_sample, conditional_asr, fpr,
    full_classification_metrics, jsma_on, load_dataset, mass_concentration,
    quiet, set_all_seeds, train_mlp, train_rf, write_csv,
    zero_perturbation_floor,
)

NES_ATTACK_SEED = 0
CKPT = ROOT / "models/saved"


def main() -> int:
    which = sys.argv[1]
    n_threads = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    import torch
    torch.set_num_threads(n_threads)

    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.attacks.nes import NESAttack

    ds = load_dataset(which)
    print(f"[{which}] X_train {ds.X_train.shape}  X_test {ds.X_test.shape}  "
          f"n_mutable {ds.n_mutable}", flush=True)
    X_attack = attack_sample(ds.X_test, ds.y_test, N_SAMPLES)
    cons = FeatureConstraints(mask=ds.feature_mask)
    mut_idx = np.where(ds.feature_mask)[0]
    CKPT.mkdir(parents=True, exist_ok=True)

    rows = []

    def record(kind, seed, model, train_secs):
        pred = model.predict(ds.X_test)
        met = full_classification_metrics(ds.y_test, pred)
        row = {
            "dataset": which, "target": kind, "training_seed": seed,
            "n_threads": n_threads,
            **met, "fpr": fpr(ds.y_test, pred),
            "zero_perturbation_floor": zero_perturbation_floor(model, X_attack),
            "train_secs": round(train_secs, 1),
        }

        # NES applies to both target types. Attack seed fixed at 0.
        t0 = time.time()
        set_all_seeds(NES_ATTACK_SEED)
        with quiet():
            Xa = NESAttack(model, cons, sigma=0.01, iterations=200).generate(X_attack)
        raw, cond, det = conditional_asr(model, X_attack, Xa)
        conc = mass_concentration(X_attack, Xa, mut_idx)
        row.update({
            "nes_asr_raw": raw, "nes_asr_conditional": cond,
            "nes_n_detected_pre_attack": det,
            "nes_attack_seed": NES_ATTACK_SEED,
            "nes_secs": round(time.time() - t0, 1),
            "nes_normalised_entropy": conc["normalised_entropy"],
            "nes_gini": conc["gini"],
        })

        # JSMA needs gradients, so MLP only. The paper already says this.
        if kind == "mlp":
            t0 = time.time()
            with quiet():
                Xj = jsma_on(model, cons, X_attack)
            jraw, jcond, jdet = conditional_asr(model, X_attack, Xj)
            jconc = mass_concentration(X_attack, Xj, mut_idx)
            row.update({
                "jsma_asr_raw": jraw, "jsma_asr_conditional": jcond,
                "jsma_n_detected_pre_attack": jdet,
                "jsma_secs": round(time.time() - t0, 1),
                "jsma_normalised_entropy": jconc["normalised_entropy"],
                "jsma_gini": jconc["gini"],
            })

        rows.append(row)
        write_csv(rows, f"c1_baseline_{which}.csv")
        print(f"  [{which}] {kind} seed={seed} acc={met['accuracy']:.5f} "
              f"f1={met['f1']:.5f} fpr={row['fpr']:.5f} floor={row['zero_perturbation_floor']:.3f} "
              f"nes_cond={100*cond:.2f}%"
              + (f" jsma_cond={100*row['jsma_asr_conditional']:.2f}%" if kind == "mlp" else "")
              + f" ({train_secs:.0f}s train)", flush=True)

    # ---------------- MLP arm ----------------
    for seed in SEEDS:
        ck = CKPT / f"r3_mlp_{which}_seed{seed}.pt"
        t0 = time.time()
        if ck.exists():
            from adversim.models.mlp import MLPIDS
            m = MLPIDS(n_features=ds.n_features)
            m.load(ck)
            print(f"  [{which}] mlp seed={seed} reusing checkpoint", flush=True)
        else:
            m = train_mlp(ds.X_train, ds.y_train, seed=seed)
            m.save(ck)
        record("mlp", seed, m, time.time() - t0)

    # ---------------- Random Forest arm ----------------
    for seed in SEEDS:
        t0 = time.time()
        rf = train_rf(ds.X_train, ds.y_train, seed=seed, n_jobs=n_threads)
        record("rf", seed, rf, time.time() - t0)

    # ---------------- summary ----------------
    import pandas as pd
    df = pd.DataFrame(rows)
    summ = []
    metrics = ["accuracy", "precision", "recall", "f1", "fpr",
               "nes_asr_conditional", "jsma_asr_conditional"]
    for kind, g in df.groupby("target"):
        for col in metrics:
            if col not in g or g[col].isna().all():
                continue
            v = g[col].dropna().values
            summ.append({
                "dataset": which, "target": kind, "metric": col, "n_models": len(v),
                "mean": v.mean(), "sd": v.std(ddof=1),
                "min": v.min(), "max": v.max(), "range": v.max() - v.min(),
                "spread_as_pct_of_mean": (100 * (v.max() - v.min()) / v.mean()
                                          if v.mean() else np.nan),
            })
    write_csv(summ, f"c1_baseline_summary_{which}.csv")
    print(f"[{which}] C1 done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
