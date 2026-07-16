"""Aggregate seed-level runs into the two comparison deliverables.

Reads only what actually ran:
    results/baselines_seeds.csv   <- scripts/run_baselines.py
    results/asr_seeds.csv         <- scripts/run_attack_suite.py

Writes:
    results/baselines_comparison.csv
    results/asr_comparison.csv

Nothing is imputed. A combination that was never run simply does not appear,
and rows recorded with a FAILED status are carried through as failures rather
than dropped.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["accuracy", "precision", "recall", "f1", "fpr"]


def read_shards(results_dir: Path, stem: str, **kwargs) -> pd.DataFrame | None:
    """Concatenate every results/<stem>*.csv shard.

    Parallel runs write to separate shards so two processes never append to
    the same file; aggregation stitches them back together here.
    """
    shards = sorted(results_dir.glob(f"{stem}*.csv"))
    frames = []
    for p in shards:
        try:
            df = pd.read_csv(p, **kwargs)
        except Exception as e:
            print(f"  WARNING: could not read {p}: {e}")
            continue
        if len(df):
            df["_shard"] = p.name
            frames.append(df)
    if not frames:
        return None
    print(f"  {stem}: {len(shards)} shard(s) -> {sum(len(f) for f in frames)} rows")
    return pd.concat(frames, ignore_index=True)


def agg(series: pd.Series) -> tuple[float, float, int, str]:
    """mean, sd, n, and the raw per-seed values as a string."""
    vals = [float(v) for v in series if pd.notna(v)]
    if not vals:
        return float("nan"), float("nan"), 0, ""
    mean = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return mean, sd, len(vals), ";".join(f"{v:.6f}" for v in vals)


def build_baselines(results_dir: Path, dst: Path) -> None:
    df = read_shards(results_dir, "baselines_seeds")
    if df is None:
        print("  skip baselines: no baselines_seeds*.csv found")
        return
    df = df.drop_duplicates(subset=["dataset", "split", "model", "seed"],
                            keep="last")
    ok = df[df["status"] == "ok"].copy()
    failed = df[df["status"] != "ok"]

    rows = []
    for (dataset, split, model), g in ok.groupby(["dataset", "split", "model"],
                                                 sort=False):
        row = {
            "dataset": dataset, "split": split, "model": model,
            "n_seeds": g["seed"].nunique(),
            "seeds": ";".join(str(s) for s in sorted(g["seed"].unique())),
            "n_train": int(g["n_train"].iloc[0]),
            "n_test": int(g["n_test"].iloc[0]),
            "n_features": int(g["n_features"].iloc[0]),
            "n_mutable": int(g["n_mutable"].iloc[0]),
            "test_attack_ratio": round(float(g["test_attack_ratio"].iloc[0]), 6),
        }
        for m in METRICS:
            mean, sd, n, vals = agg(g[m])
            row[f"{m}_mean"] = round(mean, 6)
            row[f"{m}_sd"] = round(sd, 6)
            row[f"{m}_values"] = vals
        row["single_run"] = row["n_seeds"] == 1
        rows.append(row)

    for r in failed.itertuples():
        rows.append({
            "dataset": r.dataset, "split": r.split, "model": r.model,
            "n_seeds": 0, "seeds": "", "single_run": False,
            "status": getattr(r, "status", "FAILED"),
        })

    out = pd.DataFrame(rows)
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst, index=False)
    print(f"  wrote {dst}  ({len(out)} rows)")


def build_asr(results_dir: Path, dst: Path, baseline_split: str,
              new_split: str) -> None:
    # converters= keeps attack names literal; otherwise a control cell named
    # "none"/"null" is read as NaN and drops out of the comparison entirely.
    df = read_shards(results_dir, "asr_seeds",
                     converters={"attack": str, "seed": str})
    if df is None:
        print("  skip asr: no asr_seeds*.csv found")
        return
    # Shards from before the conditional-ASR metric existed lack that column
    # entirely; glob() order is alphabetical, not chronological, so a shard
    # like asr_seeds_rf_parity_*.csv (complete) can sort before
    # asr_seeds_rl_*.csv (older, incomplete) purely on filename ("rf_" <
    # "rl_"). drop_duplicates(keep="last") would then silently prefer the
    # incomplete row. Sorting incomplete-conditional rows first (stable sort)
    # guarantees keep="last" always prefers a shard that actually has the
    # metric, regardless of filename or glob order.
    df = df.sort_values(
        by="asr_conditional", key=lambda s: s.notna(), kind="stable"
    )
    df = df.drop_duplicates(
        subset=["dataset", "split", "target", "attack", "seed"], keep="last"
    )
    ok = df[df["status"] == "ok"].copy()

    # One aggregate per (dataset, split, target, attack).
    recs = {}
    for (dataset, split, target, attack), g in ok.groupby(
        ["dataset", "split", "target", "attack"], sort=False
    ):
        mean, sd, n, vals = agg(pd.to_numeric(g["asr"], errors="coerce"))
        l2_mean, _, _, _ = agg(pd.to_numeric(g["l2"], errors="coerce"))
        deterministic = set(g["seed"]) == {"det"}
        cond = (pd.to_numeric(g["asr_conditional"], errors="coerce")
                if "asr_conditional" in g.columns else pd.Series(dtype=float))
        c_mean, c_sd, _, c_vals = agg(cond)
        recs[(dataset, split, target, attack)] = {
            "asr_mean": mean, "asr_sd": sd, "n_seeds": n,
            "asr_values": vals, "l2_mean": l2_mean,
            "cond_mean": c_mean, "cond_sd": c_sd, "cond_values": c_vals,
            "n_samples": int(g["n"].iloc[0]),
            "single_run": deterministic or n == 1,
            "deterministic": deterministic,
        }

    # Side-by-side old vs new. The "old -> new" axis differs by dataset:
    # NSL-KDD changes evaluation protocol (random -> official), CICIDS2017
    # changes dataset release (original -> corrected). Both are expressed as
    # (dataset, split) endpoints so one table covers them.
    comparisons = [
        ("nsl-kdd: random -> official",
         ("nsl-kdd", baseline_split), ("nsl-kdd", new_split)),
        ("cicids2017: original -> corrected",
         ("cicids2017", "random"), ("cicids2017-corrected", "random")),
    ]

    rows = []
    for label, old_key, new_key in comparisons:
        keys = [k for k in recs if (k[0], k[1]) in (old_key, new_key)]
        pairs = sorted({(k[2], k[3]) for k in keys})
        for target, attack in pairs:
            old = recs.get((*old_key, target, attack))
            new = recs.get((*new_key, target, attack))
            row = {
                "comparison": label,
                "dataset": old_key[0], "target": target, "attack": attack,
                "old_dataset": old_key[0], "old_split": old_key[1],
                "new_dataset": new_key[0], "new_split": new_key[1],
            }
            for tag, rec in (("old", old), ("new", new)):
                if rec is None:
                    row.update({
                        f"{tag}_asr_mean": "", f"{tag}_asr_sd": "",
                        f"{tag}_n_seeds": 0, f"{tag}_asr_values": "",
                        f"{tag}_l2_mean": "", f"{tag}_n_samples": "",
                        f"{tag}_single_run": "",
                        f"{tag}_asr_conditional_mean": "",
                        f"{tag}_asr_conditional_sd": "",
                        f"{tag}_asr_conditional_values": "",
                    })
                else:
                    row.update({
                        f"{tag}_asr_mean": round(rec["asr_mean"], 6),
                        f"{tag}_asr_sd": round(rec["asr_sd"], 6),
                        f"{tag}_n_seeds": rec["n_seeds"],
                        f"{tag}_asr_values": rec["asr_values"],
                        f"{tag}_l2_mean": round(rec["l2_mean"], 6),
                        f"{tag}_n_samples": rec["n_samples"],
                        f"{tag}_single_run": rec["single_run"],
                        f"{tag}_asr_conditional_mean": (
                            "" if pd.isna(rec["cond_mean"])
                            else round(rec["cond_mean"], 6)),
                        f"{tag}_asr_conditional_sd": (
                            "" if pd.isna(rec["cond_sd"])
                            else round(rec["cond_sd"], 6)),
                        f"{tag}_asr_conditional_values": rec["cond_values"],
                    })
            if old is not None and new is not None:
                delta = new["asr_mean"] - old["asr_mean"]
                row["asr_delta_pp"] = round(100 * delta, 4)
                row["direction"] = (
                    "up" if delta > 1e-9 else "down" if delta < -1e-9 else "flat"
                )
                if not pd.isna(old["cond_mean"]) and not pd.isna(new["cond_mean"]):
                    cd = new["cond_mean"] - old["cond_mean"]
                    row["asr_conditional_delta_pp"] = round(100 * cd, 4)
                    row["conditional_direction"] = (
                        "up" if cd > 1e-9 else "down" if cd < -1e-9 else "flat"
                    )
                else:
                    row["asr_conditional_delta_pp"] = ""
                    row["conditional_direction"] = "incomplete"
            else:
                row["asr_delta_pp"] = ""
                row["direction"] = "incomplete"
                row["asr_conditional_delta_pp"] = ""
                row["conditional_direction"] = "incomplete"
            rows.append(row)

    out = pd.DataFrame(rows)
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst, index=False)
    print(f"  wrote {dst}  ({len(out)} rows)")

    failed = df[df["status"] != "ok"]
    if len(failed):
        fp = dst.parent / "asr_failures.csv"
        failed.to_csv(fp, index=False)
        print(f"  wrote {fp}  ({len(failed)} failed cells)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--baseline-split", default="random",
                    help="which protocol counts as 'old' in the ASR comparison")
    ap.add_argument("--new-split", default="official",
                    help="which protocol counts as 'new' in the ASR comparison")
    args = ap.parse_args()

    r = Path(args.results)
    print("Building comparisons from what actually ran:")
    build_baselines(r, r / "baselines_comparison.csv")
    build_asr(r, r / "asr_comparison.csv", args.baseline_split, args.new_split)
    return 0


if __name__ == "__main__":
    sys.exit(main())
