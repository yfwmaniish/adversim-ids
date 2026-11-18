"""Round 3: perturbation-mass concentration behind each hardening arm.

PLAN.md pre-committed normalised entropy and Gini of per-feature perturbation
mass as the paper's own method (results/TRANSFERABILITY.md) for adjudicating
dense against sparse, so that a nominal label can be checked rather than
trusted. This applies it to the shortlists the two hardening arms actually
selected from, and writes results/review3/c_concentration.csv.

Why it matters for Claim B. Claim B presumes there ARE "a few features the
attack depends on". That presumption is a statement about concentration: if an
attack spreads its perturbation mass evenly over the whole mutable set, no small
ablation can suppress it, whatever the ablation. The measure is therefore a
precondition check on Claim B, not a post-hoc excuse for a null, and it was
fixed before any ablation was run.

Entropy and Gini are computed from the committed mass fractions, so this script
reads CSVs and adds no new measurement.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.review3_common import OUT, write_csv  # noqa: E402

# (label, csv, attack, nominal density from results/paper_tables.md, target)
ARMS = [
    ("CICIDS2017 MLP, JSMA (C3)", "c3_shortlist_weights.csv", "jsma", "sparse", "mlp"),
    ("CICIDS2017 RF, NES (C4)", "c4_shortlist_cicids.csv", "nes", "dense", "rf"),
    ("NSL-KDD RF, NES (C4)", "c4_shortlist_nslkdd.csv", "nes", "dense", "rf"),
]


def concentration_from_fractions(p: np.ndarray) -> dict:
    """Normalised entropy and Gini from per-feature mass fractions.

    Same definitions as review3_common.mass_concentration, which works from raw
    deltas; the fractions are that function's `mass / total`, so the two agree.
    """
    p = np.asarray(p, dtype=float)
    p = p[np.isfinite(p)]
    k = len(p)
    if k == 0 or p.sum() <= 0:
        return {}
    p = p / p.sum()
    nz = p[p > 0]
    norm_ent = float(-(nz * np.log(nz)).sum() / np.log(k)) if k > 1 else float("nan")
    s = np.sort(p)
    cum = np.arange(1, k + 1)
    gini = float((2 * (cum * s).sum()) / (k * s.sum()) - (k + 1) / k)
    srt = np.sort(p)[::-1]
    return {
        "n_mutable_features": k,
        "normalised_entropy": norm_ent,
        "gini": gini,
        "top1_mass_share": float(srt[0]),
        "top2_mass_share": float(srt[:2].sum()),
        "top3_mass_share": float(srt[:3].sum()),
        "n_features_holding_half_the_mass": int(np.searchsorted(np.cumsum(srt), 0.5) + 1),
        "n_features_with_mass": int((p > 0).sum()),
    }


def main() -> int:
    rows = []
    for label, csv, attack, nominal, target in ARMS:
        p = OUT / csv
        if not p.exists():
            print(f"  {csv}: not written yet, skipped", flush=True)
            continue
        d = pd.read_csv(p)
        c = concentration_from_fractions(d.mass_fraction.values)
        if not c:
            print(f"  {csv}: no mass, skipped", flush=True)
            continue
        # A concentrated attack is one where removing a few features could
        # matter at all. Half the mass in at most 3 of 22 features is the
        # regime Claim B describes; needing 8 or more is not.
        rows.append({
            "arm": label, "target": target, "attack": attack,
            "nominal_density_paper_tables": nominal, **c,
            "claimB_precondition_met": bool(c["n_features_holding_half_the_mass"] <= 3),
            "source_csv": f"results/review3/{csv}",
        })
        print(f"  {label:28s} entropy={c['normalised_entropy']:.4f} "
              f"gini={c['gini']:.4f} top2={100*c['top2_mass_share']:.1f}% "
              f"half-mass in {c['n_features_holding_half_the_mass']} feature(s)",
              flush=True)
    if not rows:
        print("no shortlist CSVs present yet")
        return 1
    write_csv(rows, "c_concentration.csv")
    print("concentration done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
