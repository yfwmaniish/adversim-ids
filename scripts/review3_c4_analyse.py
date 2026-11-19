"""Round 3, C4 analysis: applies the PLAN.md Claim A rule to the Random Forest.

Reads c4_sweep_{nslkdd,cicids}_merged.csv (produced by review3_merge_shards.py)
and writes, with a `dataset` column so both settings stack in one table:

  c4_cells_summary.csv    mean conditional ASR and bootstrap 95% CI per size
  c4_tier_retention.csv   Tier 1 retention per size
  c4_rho.csv              Spearman rho with a bootstrap interval over subset
                          seeds, over the same three size ranges as C2
  c4_monotonicity.csv     consecutive-size differences with bootstrap SE
  c4_saturation.csv       the same ceiling diagnostic C2 reports
  c4_claimA_verdict.csv   the pre-registered verdict, per dataset

THE ONE DIFFERENCE FROM C2, STATED RATHER THAN HIDDEN. The pre-registered rule
has two halves: A1 over every dense attack, A2 over every sparse attack. The
paper's sparse attacks are JSMA, ZOO and RL-DQN. JSMA needs input gradients and
so does not apply to a forest, which the paper already states, and ZOO was not
affordable at this sample size. The RF setting therefore has NO sparse attack to
test, so A2 is not failed here, it is untestable. That is recorded as
A2_testable = False and caps the verdict at "partial (dense half only)" rather
than being quietly scored as a pass. Reading A2 as vacuously true would turn an
absence of evidence into a replication, which the plan forbids.

Rule, quoted from PLAN.md and applied without modification:
  A1  for EVERY dense attack, rho >= 0.9 and bootstrap 95% lower bound > 0.5
  A2  for EVERY sparse attack, the nested curve is non-decreasing across the
      ordered sizes, permitting any decrease no larger than one bootstrap
      standard error of that consecutive-size difference
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.review3_common import (  # noqa: E402
    BOOTSTRAP_SEED, N_BOOT, OUT, boot_mean_ci, spearman_boot, write_csv,
)

DENSE = ["fgsm", "pgd", "nes"]        # from results/paper_tables.md
SPARSE = ["jsma", "zoo", "rl_dqn"]    # from results/paper_tables.md
# Tier 1 size and the Tier 1+2 pool size per dataset, from the committed
# taxonomies: NSL-KDD 16 + 12, CICIDS2017 corrected 22 + 16.
TIER1 = {"nslkdd": 16, "cicids": 22}
TIER12 = {"nslkdd": 28, "cicids": 38}
EXPECTED_CELLS = {"nslkdd": 105, "cicids": 120}
# One bootstrap stream per dataset, keyed on the dataset name and not on loop
# position. A single shared RNG made the CICIDS2017 intervals depend on how
# many NSL-KDD cells existed, because every NSL-KDD draw advanced the same
# stream first: a CICIDS diagnostic was a function of an unrelated dataset's
# completeness. Keying on the name also makes the output independent of the
# loop order, so analysing one dataset alone gives the same numbers as
# analysing both. Point estimates (rho, means, consecutive-size differences)
# never used the RNG and are unaffected either way; only the resampled
# interval endpoints and bootstrap standard errors move.
DATASET_STREAM = {"nslkdd": 0, "cicids": 1}
LABEL = {"nslkdd": "NSL-KDD random split, Random Forest",
         "cicids": "CICIDS2017 corrected, Random Forest"}


def density(attack: str) -> str:
    return ("dense" if attack in DENSE else
            "sparse" if attack in SPARSE else "unclassified")


def main() -> int:
    summ_rows, tier_rows, rho_rows, mono_rows, sat_rows, vrows = [], [], [], [], [], []

    for which in ("nslkdd", "cicids"):
        rng = np.random.default_rng([BOOTSTRAP_SEED, DATASET_STREAM[which]])
        p = OUT / f"c4_sweep_{which}_merged.csv"
        if not p.exists():
            print(f"  {which}: no merged sweep yet, skipped", flush=True)
            continue
        # Deliberately the default parser, NOT review3_common.read_results_csv.
        # This script reads the merged sweep and never rewrites it, so the
        # resume-path hazard that helper exists for does not arise here, and the
        # parse is the same on every run and therefore self-consistent. The
        # exact-parse variant was checked: asr_conditional, which drives every
        # rho, mean, monotonicity and verdict in this file, is bit-identical
        # under both parsers. Only normalised_entropy, gini and linf_mean differ,
        # by one unit in the last place, which would move
        # mean_normalised_entropy and mean_gini in c4_cells_summary.csv without
        # changing any reported finding. Switching it is therefore all cost and
        # no benefit, and this round forbids moving a committed number for no
        # reason.
        df = pd.read_csv(p)
        df = df[df.arm == "nested"]
        complete = len(df) == EXPECTED_CELLS[which]
        print(f"{which}: {len(df)} of {EXPECTED_CELLS[which]} cells"
              f"{'' if complete else '  (INCOMPLETE, verdict withheld)'}", flush=True)

        ranges = {
            "all sizes (decision range)": lambda s: True,
            f"Tier 1 only (4 to {TIER1[which]})": lambda s: s <= TIER1[which],
            f"excluding unconstrained extension (4 to {TIER12[which]})":
                lambda s: s <= TIER12[which],
        }

        # ---------------- per-size summary ----------------
        for (size, attack), g in df.groupby(["size", "attack"]):
            vals = 100 * g.asr_conditional.values
            m, lo, hi = boot_mean_ci(vals, rng)
            summ_rows.append({
                "dataset": which, "target": "rf", "size": size, "attack": attack,
                "n_cells": len(g), "mean_cond_asr_pct": m,
                "boot_lo_pct": lo, "boot_hi_pct": hi,
                "sd_pp": vals.std(ddof=1) if len(vals) > 1 else np.nan,
                "min_pct": vals.min(), "max_pct": vals.max(),
                "tier1_retention": g.tier1_retention.mean(),
                "mean_normalised_entropy": g.normalised_entropy.mean(),
                "mean_gini": g.gini.mean(),
                "unconstrained_extension": bool(g.unconstrained_extension.iloc[0]),
                "mean_secs": g.secs.mean(),
            })
            tier_rows.append({"dataset": which, "size": size,
                              "tier1_count": g.tier1.mean(),
                              "tier1_retention": g.tier1_retention.mean(),
                              "n_cells": len(g)})

        for attack in sorted(df.attack.unique()):
            a = df[df.attack == attack]
            seeds = sorted(a.subset_seed.unique())

            def matrix(sizes):
                mat = np.full((len(seeds), len(sizes)), np.nan)
                for i, sd in enumerate(seeds):
                    for j, sz in enumerate(sizes):
                        v = a[(a.subset_seed == sd) & (a["size"] == sz)].asr_conditional
                        if len(v):
                            mat[i, j] = 100 * v.mean()
                return mat

            # ---------------- rho ----------------
            for label, keep in ranges.items():
                sizes = sorted(s for s in a["size"].unique() if keep(s))
                if len(sizes) < 3:
                    continue
                mat = matrix(sizes)
                # Drop any subset seed that is not yet complete over this range
                # rather than imputing it. Reported as n_subset_seeds.
                mat = mat[~np.isnan(mat).any(axis=1)]
                if len(mat) < 2:
                    continue
                point, lo, hi, share1 = spearman_boot(sizes, mat, rng)
                rho_rows.append({
                    "dataset": which, "target": "rf", "attack": attack,
                    "density": density(attack), "range": label,
                    "n_sizes": len(sizes), "n_subset_seeds": len(mat),
                    "rho": point, "boot_lo": lo, "boot_hi": hi,
                    "share_rho_exactly_1": share1,
                    "meets_A1": bool(point >= 0.9 and lo > 0.5),
                    "data_complete": complete,
                })

            # ---------------- monotonicity ----------------
            sizes = sorted(a["size"].unique())
            mat = matrix(sizes)
            for j in range(len(sizes) - 1):
                diffs = mat[:, j + 1] - mat[:, j]
                diffs = diffs[~np.isnan(diffs)]
                if len(diffs) < 2:
                    continue
                boot = np.array([diffs[rng.integers(0, len(diffs), len(diffs))].mean()
                                 for _ in range(N_BOOT)])
                se = float(boot.std(ddof=1))
                d = float(diffs.mean())
                mono_rows.append({
                    "dataset": which, "target": "rf", "attack": attack,
                    "density": density(attack),
                    "from_size": sizes[j], "to_size": sizes[j + 1],
                    "n_subset_seeds": len(diffs),
                    "mean_diff_pp": d, "boot_se_pp": se,
                    "ok_non_decreasing": bool(d >= -se),
                })

            # ---------------- saturation diagnostic ----------------
            per_size = a.groupby("size").asr_conditional.mean() * 100
            ss = sorted(per_size.index)
            vals = per_size.round(4)
            n_tied = int((vals == vals.max()).sum())
            steps = [float(per_size[ss[j + 1]] - per_size[ss[j]])
                     for j in range(len(ss) - 1)]
            worst = min(steps) if steps else float("nan")
            sat_rows.append({
                "dataset": which, "target": "rf", "attack": attack,
                "density": density(attack),
                "asr_at_smallest_size_pct": float(per_size[ss[0]]),
                "asr_at_largest_size_pct": float(per_size[ss[-1]]),
                "total_range_pp": float(per_size.max() - per_size.min()),
                "headroom_at_smallest_size_pp": float(100 - per_size[ss[0]]),
                "saturated_at_smallest_size": bool(per_size[ss[0]] >= 95.0),
                "n_distinct_values": int(vals.nunique()),
                "n_tied_at_ceiling": n_tied,
                "ceiling_pct": float(vals.max()),
                "largest_decrease_pp": worst,
                "rho_capped_by_ties": bool(n_tied >= 2),
                "note": ("at the ceiling from the smallest size tested, so this "
                         "dataset cannot test size-scaling for this attack"
                         if per_size[ss[0]] >= 95.0 else
                         f"rises from {per_size[ss[0]]:.1f}% then plateaus with "
                         f"{n_tied} sizes tied at the ceiling; Spearman is "
                         f"tie-penalised so rho cannot reach 1" if n_tied >= 2 else
                         "has headroom and no ceiling ties, size-scaling is testable"),
            })

        # ---------------- verdict ----------------
        dec = [r for r in rho_rows
               if r["dataset"] == which and r["range"] == "all sizes (decision range)"]
        dense_rows = [r for r in dec if r["density"] == "dense"]
        a1 = bool(dense_rows) and all(r["meets_A1"] for r in dense_rows)
        sparse_present = sorted({a for a in df.attack.unique() if density(a) == "sparse"})
        a2_testable = bool(sparse_present)
        if not complete:
            verdict = "pending (sweep incomplete)"
        elif a1 and not a2_testable:
            verdict = "partial (dense half only; no sparse attack applies to a forest)"
        elif a1:
            sm = [r for r in mono_rows
                  if r["dataset"] == which and r["density"] == "sparse"]
            verdict = ("replicate" if sm and all(r["ok_non_decreasing"] for r in sm)
                       else "partial")
        else:
            verdict = "does not replicate"
        satd = [r for r in sat_rows if r["dataset"] == which]
        vrows.append({
            "setting": LABEL[which], "claim": "A", "target": "rf",
            "n_cells": len(df), "n_cells_expected": EXPECTED_CELLS[which],
            "data_complete": complete,
            "A1_dense_scale_with_size": a1,
            "A1_detail": "; ".join(
                f"{r['attack']} rho={r['rho']:.3f} "
                f"CI[{r['boot_lo']:.3f},{r['boot_hi']:.3f}] "
                f"{'pass' if r['meets_A1'] else 'FAIL'}" for r in dense_rows),
            "A2_testable": a2_testable,
            "A2_sparse_monotone": "" if not a2_testable else all(
                r["ok_non_decreasing"] for r in mono_rows
                if r["dataset"] == which and r["density"] == "sparse"),
            "A2_detail": ("no sparse attack in this setting: JSMA needs input "
                          "gradients and does not apply to a forest, ZOO was not "
                          "affordable at this sample size. A2 is untestable here, "
                          "not passed." if not a2_testable else ""),
            "attacks_present": ";".join(sorted(df.attack.unique())),
            "verdict": verdict,
            "decision_range": "all sizes",
            "rule_source": "results/review3/PLAN.md",
            "source_csv": f"results/review3/c4_sweep_{which}_merged.csv",
            "saturation_note": "; ".join(f"{r['attack']}: {r['note']}" for r in satd),
        })
        print(f"  Claim A on {LABEL[which]}: {verdict.upper()}  (A1={a1}, "
              f"A2 testable={a2_testable})", flush=True)

    if not summ_rows:
        print("no C4 sweep output yet")
        return 1
    write_csv(summ_rows, "c4_cells_summary.csv")
    write_csv(tier_rows, "c4_tier_retention.csv")
    write_csv(rho_rows, "c4_rho.csv")
    write_csv(mono_rows, "c4_monotonicity.csv")
    write_csv(sat_rows, "c4_saturation.csv")
    write_csv(vrows, "c4_claimA_verdict.csv")
    print("C4 analysis done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
