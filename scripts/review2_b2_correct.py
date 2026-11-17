"""B2 post-hoc: Holm and BH correction within the non-content ablation family.

B2 runs 9 comparisons per protocol (6 singles, 3 pairs). Part A applies a
multiple-comparison correction to every family of tests in the paper, so the
same discipline is applied here rather than quoting B2's raw p-values.

Two families, both stated explicitly:
  (a) within one protocol, m = 9
  (b) both protocols together, m = 18

Reuses holm() and benjamini_hochberg() from scripts/review2_part_a_stats.py so
the correction is implemented once.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.review2_part_a_stats import benjamini_hochberg, holm  # noqa: E402
from scripts.review2_common import write_csv  # noqa: E402

OUT = ROOT / "results/review2"


def main() -> int:
    frames = []
    for proto in ("random", "official"):
        p = OUT / f"b2_noncontent_ablations_{proto}.csv"
        if not p.exists():
            print(f"missing {p.name}, skipping")
            continue
        d = pd.read_csv(p)
        d["protocol"] = proto
        frames.append(d)
    if not frames:
        print("nothing to correct")
        return 1

    rows = []
    allf = pd.concat(frames, ignore_index=True)
    for test in ("welch_p", "mwu_p"):
        allf[f"holm_all_{test}"] = holm(allf[test].values)
        allf[f"bh_all_{test}"] = benjamini_hochberg(allf[test].values)
    for proto, g in allf.groupby("protocol"):
        idx = g.index
        for test in ("welch_p", "mwu_p"):
            allf.loc[idx, f"holm_within_{test}"] = holm(g[test].values)
            allf.loc[idx, f"bh_within_{test}"] = benjamini_hochberg(g[test].values)

    for _, r in allf.iterrows():
        rows.append({
            "protocol": r.protocol, "phase": r.phase, "dropped": r.dropped,
            "baseline_mean_pct": r.baseline_mean_pct,
            "ablated_mean_pct": r.ablated_mean_pct,
            "point_reduction_x": r.point_reduction_x,
            "direction": ("hardening (ablated lower)" if r.point_reduction_x > 1
                          else "HARMFUL (ablated higher)"),
            "welch_p": r.welch_p,
            "welch_holm_within_protocol_m9": r.holm_within_welch_p,
            "welch_holm_both_protocols_m18": r.holm_all_welch_p,
            "welch_bh_within_protocol": r.bh_within_welch_p,
            "mwu_p": r.mwu_p,
            "mwu_holm_within_protocol_m9": r.holm_within_mwu_p,
            "mwu_holm_both_protocols_m18": r.holm_all_mwu_p,
            "mwu_bh_within_protocol": r.bh_within_mwu_p,
            "raw_below_05": bool(min(r.welch_p, r.mwu_p) < 0.05),
            "survives_holm_within": bool(min(r.holm_within_welch_p,
                                             r.holm_within_mwu_p) < 0.05),
            "survives_holm_both": bool(min(r.holm_all_welch_p,
                                           r.holm_all_mwu_p) < 0.05),
        })
    df = write_csv(rows, "b2_noncontent_multiplicity.csv")
    n_raw = int(df.raw_below_05.sum())
    n_holm = int(df.survives_holm_within.sum())
    print(f"{len(df)} comparisons; {n_raw} below 0.05 raw; "
          f"{n_holm} survive Holm within protocol; "
          f"{int(df.survives_holm_both.sum())} survive Holm over both protocols")
    print(df[df.raw_below_05][["protocol", "dropped", "direction", "welch_p",
                               "welch_holm_within_protocol_m9", "mwu_p",
                               "mwu_holm_within_protocol_m9"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
