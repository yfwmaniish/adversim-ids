"""Family C-exploratory analysis of the random-pair control.

PLAN.md registers twenty randomly chosen Tier 1 pairs as a reference
distribution for what an arbitrary pair achieves, with Benjamini-Hochberg
applied within the setting and the family labelled exploratory. No replicate or
does-not-replicate decision rests on anything in this file.

Sources, all persisted CSVs and never stdout:
  results/review3/c3_random_pair_control.csv   the twenty control pairs
  results/review3/c3_per_seed.csv              the ten baseline seeds
  results/review3/c3_reduction.csv             the chosen pair, for comparison
  results/review3/c3_selection_phase.csv       single-feature ablations

Welch is computed from the persisted group summaries. That is exact rather than
an approximation: Welch's t depends on the two means, the two sample standard
deviations and the two sample sizes and on nothing else, and sd_pp is already
ddof=1. Mann-Whitney is deliberately absent, because it needs the per-seed
control values and the control phase persists only aggregates; adding it would
mean re-running, and the family is explicitly not decision-bearing, so the
second test would buy nothing. Reported as Welch-only rather than quietly
substituting a different test.

The pre-registered comparison in PLAN.md needs no p-value at all: the chosen
pair counts as clearly above an arbitrary pair only if it exceeds the 95th
percentile of this distribution. That verdict is computed here too, with the
same pandas linear-interpolation quantile the renderer uses, so the document
and this CSV cannot disagree.

Reuses benjamini_hochberg() from scripts/review2_part_a_stats.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.review2_part_a_stats import benjamini_hochberg  # noqa: E402
from scripts.review3_common import read_results_csv, write_csv  # noqa: E402

OUT = ROOT / "results/review3"


def welch_from_summary(m1, s1, n1, m2, s2, n2):
    """Welch t and two-sided p from group summaries. Exact, not approximate."""
    v1, v2 = s1 ** 2 / n1, s2 ** 2 / n2
    denom = np.sqrt(v1 + v2)
    if denom == 0:
        return float("nan"), 1.0
    t = (m1 - m2) / denom
    df = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1))
    return float(t), float(2 * stats.t.sf(abs(t), df))


def main() -> int:
    ctl = read_results_csv(OUT / "c3_random_pair_control.csv")
    per = read_results_csv(OUT / "c3_per_seed.csv")
    red = read_results_csv(OUT / "c3_reduction.csv")

    b = per[per.arm == "baseline"].cond_pct.values
    bm, bs, bn = float(b.mean()), float(b.std(ddof=1)), int(len(b))

    chosen_row = red.iloc[0]
    chosen_pair = str(chosen_row.pair)
    chosen_x = float(chosen_row.point_reduction_x)

    ts, ps = [], []
    for r in ctl.itertuples():
        t, p = welch_from_summary(bm, bs, bn,
                                  float(r.ablated_mean_pct), float(r.sd_pp),
                                  int(r.n_seeds))
        ts.append(t)
        ps.append(p)
    q = benjamini_hochberg(np.array(ps))

    v = ctl.point_reduction_x.replace([np.inf, -np.inf], np.nan).dropna()
    p95 = float(v.quantile(0.95))

    rows = []
    for i, r in enumerate(ctl.itertuples()):
        rows.append({
            "control_index": int(r.control_index),
            "pair": r.pair,
            "n_seeds": int(r.n_seeds),
            "baseline_mean_pct": bm,
            "baseline_sd_pp": bs,
            "n_baseline_seeds": bn,
            "ablated_mean_pct": float(r.ablated_mean_pct),
            "sd_pp": float(r.sd_pp),
            "point_reduction_x": float(r.point_reduction_x),
            "boot_lo_x": float(r.boot_lo_x),
            "boot_hi_x": float(r.boot_hi_x),
            "welch_t": ts[i],
            "welch_p": ps[i],
            "bh_q_within_setting": float(q[i]),
            "bh_q_under_0p05": bool(q[i] < 0.05),
            "boot_lo_above_3": bool(float(r.boot_lo_x) > 3),
            "beats_chosen_pair": bool(float(r.point_reduction_x) > chosen_x),
            "contains_flow_iat_min": bool("Flow IAT Min" in str(r.pair)),
        })
    write_csv(rows, "c3_control_pairs.csv")

    n_beat = sum(x["beats_chosen_pair"] for x in rows)
    n_sig = sum(x["bh_q_under_0p05"] for x in rows)
    n_lo3 = sum(x["boot_lo_above_3"] for x in rows)
    summ = [{
        "setting": "CICIDS2017 MLP",
        "family": "C-exploratory",
        "correction": "Benjamini-Hochberg within setting",
        "test": "Welch from persisted group summaries",
        "decision_bearing": False,
        "n_control_pairs": int(len(ctl)),
        "n_seeds_per_control_pair": int(ctl.n_seeds.iloc[0]),
        "baseline_mean_pct": bm,
        "baseline_sd_pp": bs,
        "n_baseline_seeds": bn,
        "control_min_x": float(v.min()),
        "control_median_x": float(v.median()),
        "control_p95_x": p95,
        "control_max_x": float(v.max()),
        "chosen_pair": chosen_pair,
        "chosen_point_reduction_x": chosen_x,
        "chosen_boot_lo_x": float(chosen_row.boot_lo_x),
        "chosen_boot_hi_x": float(chosen_row.boot_hi_x),
        "chosen_exceeds_control_p95": bool(chosen_x > p95),
        "n_control_pairs_beating_chosen": int(n_beat),
        "n_control_pairs_bh_significant": int(n_sig),
        "n_control_pairs_boot_lo_above_3": int(n_lo3),
        "chosen_boot_lo_above_3": bool(float(chosen_row.boot_lo_x) > 3),
    }]
    write_csv(summ, "c3_control_summary.csv")

    print(f"  baseline {bm:.3f}% sd {bs:.3f} over {bn} seeds", flush=True)
    print(f"  control: min {v.min():.3f}x median {v.median():.3f}x "
          f"p95 {p95:.3f}x max {v.max():.3f}x", flush=True)
    print(f"  chosen {chosen_pair}: {chosen_x:.3f}x "
          f"[{chosen_row.boot_lo_x:.3f}, {chosen_row.boot_hi_x:.3f}]", flush=True)
    print(f"  chosen exceeds control p95: {chosen_x > p95}", flush=True)
    print(f"  control pairs beating chosen: {n_beat} of {len(ctl)}", flush=True)
    print(f"  control pairs BH q<0.05: {n_sig} of {len(ctl)}", flush=True)
    print(f"  control pairs boot_lo>3: {n_lo3} of {len(ctl)} "
          f"(chosen: {float(chosen_row.boot_lo_x) > 3})", flush=True)
    print("C3 control analysis done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
