"""B3: per-attack-family recall on KDDTest+, baseline versus ablated.

The attack-family labels are available: the attack-type string is in the
`label` column of the raw KDDTest+ file, and the DoS/Probe/R2L/U2R mapping is
already committed as ATTACK_CATEGORIES in scripts/fix_accuracy.py. That
mapping is parsed from the source and used verbatim; nothing is guessed. See
results/review2/b3_family_label_availability.csv.

Baseline: the three re-derived full-feature target models (training seeds
0, 1, 2), matching the paper's three-model convention.
Ablated: the paper's recommended pair (num_root, num_access_files) removed
from the model input entirely, five ablated-model training seeds.

Recall per family is the share of that family's KDDTest+ flows the model
labels as an attack. Wilson 95% intervals are reported because U2R has only
67 flows and a point estimate there is meaningless on its own.
"""
from __future__ import annotations

import ast
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.review2_common import SEEDS, load_fullfeature, train_mlp, write_csv  # noqa: E402

PAIR = ["num_root", "num_access_files"]
TARGET_MODELS = [0, 1, 2]
FAMILIES = ["DoS", "Probe", "R2L", "U2R"]


def committed_attack_categories() -> dict[str, str]:
    src = (ROOT / "scripts" / "fix_accuracy.py").read_text(encoding="utf-8")
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if getattr(t, "id", None) == "ATTACK_CATEGORIES":
                    return ast.literal_eval(node.value)
    raise RuntimeError("ATTACK_CATEGORIES not found")


def wilson(k, n, alpha=0.05):
    from scipy.stats import norm
    if n == 0:
        return (float("nan"), float("nan"))
    z = float(norm.ppf(1 - alpha / 2))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = (z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d
    return max(0.0, c - h), min(1.0, c + h)


def main() -> int:
    import torch
    torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 3)

    from adversim.data.nslkdd import COLUMN_NAMES, NSLKDDDataset

    cats = committed_attack_categories()
    ds = NSLKDDDataset(split="official")
    ds.load_and_preprocess()
    names = ds.feature_names

    test_raw = pd.read_csv(ROOT / "Datasets/archive/KDDTest+.txt", header=None, names=COLUMN_NAMES)
    assert len(test_raw) == len(ds.y_test), "KDDTest+ row count mismatch"
    fam = test_raw.label.map(lambda s: "normal" if s == "normal" else cats.get(s))
    assert fam.isna().sum() == 0, f"unmapped labels: {sorted(set(test_raw.label[fam.isna()]))}"
    fam = fam.values

    rows = []

    def measure(cond_label, model_kind, seed, pred):
        for family in FAMILIES:
            sel = fam == family
            k = int(((pred == 1) & sel).sum())
            n = int(sel.sum())
            lo, hi = wilson(k, n)
            rows.append({
                "condition": cond_label, "model_kind": model_kind, "seed": seed,
                "family": family, "n_flows": n, "n_detected": k,
                "recall_pct": 100 * k / n, "wilson_lo_pct": 100 * lo,
                "wilson_hi_pct": 100 * hi, "wilson_width_pp": 100 * (hi - lo),
            })
        sel = fam == "normal"
        fp = int(((pred == 1) & sel).sum())
        rows.append({
            "condition": cond_label, "model_kind": model_kind, "seed": seed,
            "family": "normal (FPR)", "n_flows": int(sel.sum()), "n_detected": fp,
            "recall_pct": 100 * fp / sel.sum(), "wilson_lo_pct": np.nan,
            "wilson_hi_pct": np.nan, "wilson_width_pp": np.nan,
        })

    # ---- baseline: three re-derived full-feature target models ----
    for tm in TARGET_MODELS:
        m = load_fullfeature("official", tm, ds.n_features)
        measure("full-feature baseline", "target model", tm, m.predict(ds.X_test))
        print(f"  baseline target model {tm} measured", flush=True)

    # ---- ablated: pair removed, five training seeds ----
    drop_idx = [names.index(f) for f in PAIR]
    keep = [i for i in range(len(names)) if i not in drop_idx]
    for seed in SEEDS:
        t0 = time.time()
        ck = ROOT / f"models/saved/mlp_nslkdd_official_pairB_seed{seed}.pt"
        if ck.exists():
            from adversim.models.mlp import MLPIDS
            m = MLPIDS(n_features=len(keep))
            m.load(ck)
        else:
            m = train_mlp(ds.X_train[:, keep], ds.y_train, seed=seed)
            m.save(ck)
        measure(f"ablated ({'+'.join(PAIR)})", "ablated seed", seed,
                m.predict(ds.X_test[:, keep]))
        print(f"  ablated seed {seed} measured ({time.time()-t0:.0f}s)", flush=True)

    df = write_csv(rows, "b3_family_recall.csv")

    summ = []
    for family in FAMILIES + ["normal (FPR)"]:
        for cond in df.condition.unique():
            s = df[(df.family == family) & (df.condition == cond)]
            summ.append({
                "family": family, "condition": cond, "n_models": len(s),
                "n_flows": int(s.n_flows.iloc[0]),
                "mean_recall_pct": s.recall_pct.mean(),
                "sd_pp": s.recall_pct.std(ddof=1),
                "min_pct": s.recall_pct.min(), "max_pct": s.recall_pct.max(),
                "per_model_pct": ";".join(f"{v:.2f}" for v in s.recall_pct),
            })
    sdf = write_csv(summ, "b3_family_recall_summary.csv")
    print("\n" + sdf.to_string(index=False), flush=True)
    print("B3 done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
