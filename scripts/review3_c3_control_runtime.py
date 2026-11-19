"""Persist the random-pair control's per-run wall clock from its run log.

Operational metadata, not a result. It exists because the control phase of
scripts/review3_c3_hardening.py writes only aggregates per pair and never a
`secs` column, so unlike the C3 evaluation (whose timings live in the `secs`
column of c3_per_seed.csv) the control's real cost is recoverable only from the
stdout log. The log sits outside the repo in C:/tmp and will eventually be
cleaned, so this lifts the numbers into a committed CSV while they still exist.

Re-running the control cannot recover these: every checkpoint is now cached, so
a rerun reports about 1 s per run rather than the real training cost.

The log is append-only across the three launches the job needed, so the same
pair and seed can appear more than once: once as a real run and again as a
cached replay. Replays are identified as 5 s or less and dropped, and the first
real observation of each pair and seed is kept.

Usage: review3_c3_control_runtime.py [path-to-log]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.review3_common import write_csv  # noqa: E402

DEFAULT_LOG = Path("C:/tmp/review3_c3_control.log")
LINE = re.compile(r"\[ctrl(\d+)\]\s+seed=(\d+).*?\((\d+)s\)")
REPLAY_MAX_S = 5


def main() -> int:
    log = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LOG
    if not log.exists():
        print(f"  no log at {log}, nothing to do", flush=True)
        return 1

    seen, rows, n_replay = set(), [], 0
    for line in log.read_text(errors="replace").splitlines():
        m = LINE.search(line)
        if not m:
            continue
        idx, seed, secs = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if secs <= REPLAY_MAX_S:
            n_replay += 1
            continue
        if (idx, seed) in seen:
            continue
        seen.add((idx, seed))
        rows.append({"control_index": idx, "seed": seed, "secs": secs})

    rows.sort(key=lambda r: (r["control_index"], r["seed"]))
    write_csv(rows, "c3_control_runtime.csv")

    v = np.array([r["secs"] for r in rows], dtype=float)
    summ = [{
        "source_log": str(log),
        "n_real_runs": int(len(v)),
        "n_cached_replays_dropped": int(n_replay),
        "mean_s": float(v.mean()),
        "sd_s": float(v.std(ddof=1)),
        "median_s": float(np.median(v)),
        "min_s": float(v.min()),
        "max_s": float(v.max()),
        "total_s": float(v.sum()),
        "total_h": float(v.sum() / 3600),
        "committed_estimate_s_per_run": 423.1,
        "committed_estimate_total_h": 11.75,
    }]
    write_csv(summ, "c3_control_runtime_summary.csv")

    print(f"  {len(v)} real runs, {n_replay} cached replays dropped", flush=True)
    print(f"  mean {v.mean():.1f}s sd {v.std(ddof=1):.1f} median "
          f"{np.median(v):.1f} min {v.min():.0f} max {v.max():.0f}", flush=True)
    print(f"  total {v.sum()/3600:.2f} h against a committed estimate of "
          f"11.75 h at 423.1 s per run", flush=True)
    print("C3 control runtime done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
