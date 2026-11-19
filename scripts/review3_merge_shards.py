"""Merge sharded round-3 outputs into their canonical CSVs.

C1's Random Forest arm and C4's sweep were run as several processes, each
writing its own CSV so concurrent writers never race. This folds them back
together and rebuilds C1's summary. Idempotent: rerunning it is safe.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.review3_common import OUT, read_results_csv, write_csv  # noqa: E402


def merge_c1(which: str) -> None:
    main = OUT / f"c1_baseline_{which}.csv"
    shards = sorted(glob.glob(str(OUT / f"c1_baseline_{which}_rf*.csv")))
    if not main.exists() or not shards:
        return
    base = read_results_csv(main)
    parts = [base] + [read_results_csv(s) for s in shards]
    d = pd.concat(parts, ignore_index=True)
    d = d.drop_duplicates(subset=["target", "training_seed", "n_attack_flows"],
                          keep="first").sort_values(["target", "training_seed"])
    d.to_csv(main, index=False)
    print(f"  merged {len(shards)} shard(s) into c1_baseline_{which}.csv "
          f"({len(d)} rows)")

    summ = []
    for kind, g in d.groupby("target"):
        for col in ["accuracy", "precision", "recall", "f1", "fpr",
                    "nes_asr_conditional", "jsma_asr_conditional"]:
            if col not in g or g[col].isna().all():
                continue
            v = g[col].dropna().values
            summ.append({
                "dataset": which, "target": kind, "metric": col,
                "n_models": len(v), "mean": v.mean(),
                "sd": v.std(ddof=1) if len(v) > 1 else np.nan,
                "min": v.min(), "max": v.max(), "range": v.max() - v.min(),
                "spread_as_pct_of_mean": (100 * (v.max() - v.min()) / v.mean()
                                          if v.mean() else np.nan),
            })
    write_csv(summ, f"c1_baseline_summary_{which}.csv")


def merge_c4(which: str) -> None:
    shards = sorted(glob.glob(str(OUT / f"c4_sweep_{which}_shard*.csv")))
    if not shards:
        return
    d = pd.concat([read_results_csv(s) for s in shards], ignore_index=True)
    d = d.drop_duplicates(subset=["model_seed", "subset_seed", "size"],
                          keep="first").sort_values(["model_seed", "subset_seed", "size"])
    d.to_csv(OUT / f"c4_sweep_{which}_merged.csv", index=False)
    print(f"  merged {len(shards)} shard(s) into c4_sweep_{which}_merged.csv "
          f"({len(d)} rows)")


def main() -> int:
    for w in ("nslkdd", "cicids"):
        merge_c1(w)
        merge_c4(w)
    return 0


if __name__ == "__main__":
    sys.exit(main())
