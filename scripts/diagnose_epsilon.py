"""Diagnostic for Issue 1: is FGSM's epsilon bound actually enforced?

Read-only investigation. Does not modify any attack implementation, the
constraint mask, or any trained model. Runs FGSM on a small sample (default
100 rows) against the MLP target for both NSL-KDD and CICIDS2017 (original
release) under the CURRENT codebase, and reports:

  - the scaler type and observed scaled range for each dataset
  - delta = x_adv - x_clean in the space perturbation_distance() already
    operates in (i.e. whatever ds.X_test's own space is -- this script does
    not transform it, so this also answers "which space is L2 reported in")
  - max|delta|, L2(delta), Linf(delta)
  - pass/fail on max|delta| <= eps + 1e-6
  - which features got a non-zero delta, and whether that set is a subset of
    the mutable mask

Writes results/diagnostics/epsilon_enforcement.md.
"""

import sys
from pathlib import Path

import numpy as np


def diagnose(name, ds, mlp, eps=0.1, n=100):
    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.attacks.fgsm import FGSMAttack

    constraints = FeatureConstraints(mask=ds.feature_mask)
    X_all = ds.X_test[ds.y_test == 1]
    idx = np.random.RandomState(42).choice(len(X_all), min(n, len(X_all)), replace=False)
    X = X_all[idx].astype(np.float32)

    scaler = ds._scaler
    scaled_min = float(ds.X_test.min())
    scaled_max = float(ds.X_test.max())

    atk = FGSMAttack(mlp, constraints, eps=eps)
    X_adv = atk.generate(X)

    delta = X_adv - X
    max_abs = float(np.max(np.abs(delta)))
    l2 = float(np.mean(np.linalg.norm(delta, axis=1)))
    linf = float(np.mean(np.max(np.abs(delta), axis=1)))
    bound_pass = max_abs <= eps + 1e-6

    mask = ds.feature_mask
    nonzero_cols = np.where(np.any(np.abs(delta) > 1e-9, axis=0))[0]
    nonzero_names = [ds.feature_names[i] for i in nonzero_cols]
    immutable_nonzero = [ds.feature_names[i] for i in nonzero_cols if not mask[i]]
    containment_pass = len(immutable_nonzero) == 0

    return {
        "name": name,
        "scaler_type": type(scaler).__name__,
        "scaled_min": scaled_min,
        "scaled_max": scaled_max,
        "n_features": ds.n_features,
        "n_mutable": int(mask.sum()),
        "eps": eps,
        "max_abs_delta": max_abs,
        "l2_mean": l2,
        "linf_mean": linf,
        "bound_pass": bound_pass,
        "n_nonzero_features": len(nonzero_cols),
        "nonzero_features": nonzero_names,
        "immutable_nonzero": immutable_nonzero,
        "containment_pass": containment_pass,
        "n_samples": len(X),
    }


def fmt(r):
    lines = [
        f"### {r['name']}",
        "",
        f"- scaler: `{r['scaler_type']}`",
        f"- observed scaled range: [{r['scaled_min']:.6f}, {r['scaled_max']:.6f}]",
        f"- features: {r['n_features']} total, {r['n_mutable']} mutable",
        f"- eps: {r['eps']}",
        f"- N samples: {r['n_samples']}",
        f"- max elementwise |delta|: **{r['max_abs_delta']:.6f}**",
        f"- eps bound (eps + 1e-6): {r['eps'] + 1e-6:.6f}",
        f"- bound check (max|delta| <= eps): **{'PASS' if r['bound_pass'] else 'FAIL'}**",
        f"- mean L2(delta): {r['l2_mean']:.6f}",
        f"- mean Linf(delta): {r['linf_mean']:.6f}",
        f"- L2 bound if eps enforced per-mutable-feature (eps*sqrt(n_mutable)): "
        f"{r['eps'] * np.sqrt(r['n_mutable']):.6f}",
        f"- features with non-zero delta: {r['n_nonzero_features']} "
        f"of {r['n_mutable']} mutable",
        f"- non-zero-delta feature names: {r['nonzero_features']}",
        f"- non-zero delta on an IMMUTABLE feature: "
        f"{r['immutable_nonzero'] if r['immutable_nonzero'] else 'none'}",
        f"- mutable-set containment check: "
        f"**{'PASS' if r['containment_pass'] else 'FAIL'}**",
        "",
    ]
    return "\n".join(lines)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    results = []

    from adversim.data.nslkdd import NSLKDDDataset
    from adversim.data.cicids2017 import CICIDS2017Dataset
    from adversim.models.mlp import MLPIDS

    print("Loading NSL-KDD (random split) ...")
    ds_nsl = NSLKDDDataset(split="random")
    ds_nsl.load_and_preprocess()
    mlp_nsl = MLPIDS(n_features=ds_nsl.n_features)
    mlp_nsl.load("models/saved/mlp_nslkdd.pt")
    r_nsl = diagnose("NSL-KDD (random split), FGSM -> MLP", ds_nsl, mlp_nsl, n=n)
    results.append(r_nsl)
    print(f"  max|delta|={r_nsl['max_abs_delta']:.6f}  L2={r_nsl['l2_mean']:.6f}  "
          f"bound_pass={r_nsl['bound_pass']}  containment_pass={r_nsl['containment_pass']}")

    print("Loading CICIDS2017 (original release) ...")
    ds_cic = CICIDS2017Dataset()
    ds_cic.load_and_preprocess()
    mlp_cic = MLPIDS(n_features=ds_cic.n_features)
    mlp_cic.load("models/saved/mlp_cicids2017_random_seed0.pt")
    r_cic = diagnose("CICIDS2017 (original), FGSM -> MLP", ds_cic, mlp_cic, n=n)
    results.append(r_cic)
    print(f"  max|delta|={r_cic['max_abs_delta']:.6f}  L2={r_cic['l2_mean']:.6f}  "
          f"bound_pass={r_cic['bound_pass']}  containment_pass={r_cic['containment_pass']}")

    out = Path("results/diagnostics/epsilon_enforcement.md")
    out.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Epsilon enforcement diagnostic (Issue 1)",
        "",
        "Investigation only -- no attack implementation, constraint mask, or",
        "model was modified to produce this. FGSM, eps=0.1, N=%d samples per" % n,
        "dataset, current codebase (MinMaxScaler CICIDS2017 loader).",
        "",
        "**L2/Linf reporting space:** `perturbation_distance()` "
        "(`adversim/evaluation/metrics.py`) is called with whatever arrays "
        "the caller passes -- in every script in this repo (`run_attack_suite.py`, "
        "`rerun_seeds.py`, `rerun_cicids.py`, `full_benchmark.py`), that is "
        "`ds.X_test` directly, which is the *scaled* [0,1] MinMaxScaler output, "
        "never the raw feature matrix. There is no raw-space code path for L2 "
        "reporting anywhere in this codebase -- L2 has always been computed in "
        "scaled space, for both datasets, in the current code.",
        "",
        "---",
        "",
    ]
    for r in results:
        lines.append(fmt(r))
        lines.append("---")
        lines.append("")

    overall_pass = all(r["bound_pass"] and r["containment_pass"] for r in results)
    lines.append(f"## Verdict: {'CLEAN' if overall_pass else 'BUG CONFIRMED'}")
    lines.append("")
    if overall_pass:
        lines.append(
            "Both the epsilon bound and the mutable-feature containment hold "
            "on the current codebase for both datasets. The FGSM attack path "
            "is enforcing eps correctly on CICIDS2017 exactly as it does on "
            "NSL-KDD."
        )

    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {out}")
    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
