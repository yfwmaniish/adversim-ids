"""Round 3, C2 analysis: applies the PLAN.md decision rule for Claim A.

Reads c2_sweep_nested.csv and (if present) c2_sweep_model0arms.csv and writes:

  c2_cells_summary.csv      mean conditional ASR and bootstrap 95% CI per
                            arm, size and attack
  c2_rho.csv                Spearman rho per attack with a bootstrap interval
                            over subset seeds, over three size ranges
  c2_monotonicity.csv       consecutive-size differences with bootstrap SE,
                            which is what the sparse-attack rule tests
  c2_composition.csv        best-first versus worst-first ratio per size
  c2_tier_retention.csv     Tier 1 retention per arm and size
  c2_claimA_verdict.csv     replicate / partial / does not replicate, per the
                            pre-registered rule, with the numbers behind it

Decision rule, quoted from PLAN.md and applied without modification:
  A1  for EVERY dense attack, rho >= 0.9 and bootstrap 95% lower bound > 0.5
  A2  for EVERY sparse attack, the nested curve is non-decreasing across the
      ordered sizes, permitting any decrease no larger than one bootstrap
      standard error of that consecutive-size difference

Range used for the decision is all eight sizes, which is the literal reading of
"over the ordered nested sizes" in PLAN.md. Two narrower ranges are reported
alongside as context, not as the decision.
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
SPARSE = ["jsma"]                      # from results/paper_tables.md
TIER1_SIZE = 22
TIER12_SIZE = 38
RANGES = {
    "all sizes (decision range)": lambda s: True,
    "Tier 1 only (4 to 22)": lambda s: s <= TIER1_SIZE,
    "excluding unconstrained extension (4 to 38)": lambda s: s <= TIER12_SIZE,
}


def main() -> int:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    frames = []
    for g in ("nested", "model0arms"):
        p = OUT / f"c2_sweep_{g}.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    if not frames:
        print("no C2 sweep output yet")
        return 1
    df = pd.concat(frames, ignore_index=True)
    print(f"loaded {len(df)} cells, arms {sorted(df.arm.unique())}", flush=True)

    # ---------------- per-cell summary ----------------
    srows = []
    for (arm, size, attack), g in df.groupby(["arm", "size", "attack"]):
        vals = 100 * g.asr_conditional.values
        m, lo, hi = boot_mean_ci(vals, rng)
        srows.append({
            "arm": arm, "size": size, "attack": attack, "n_cells": len(g),
            "mean_cond_asr_pct": m, "boot_lo_pct": lo, "boot_hi_pct": hi,
            "sd_pp": vals.std(ddof=1) if len(vals) > 1 else np.nan,
            "min_pct": vals.min(), "max_pct": vals.max(),
            "tier1_retention": g.tier1_retention.mean(),
            "mean_normalised_entropy": g.normalised_entropy.mean(),
            "mean_gini": g.gini.mean(),
            "unconstrained_extension": bool(g.unconstrained_extension.iloc[0]),
        })
    summ = write_csv(srows, "c2_cells_summary.csv")

    # ---------------- Tier 1 retention ----------------
    rrows = []
    for (arm, size), g in df.groupby(["arm", "size"]):
        rrows.append({"arm": arm, "size": size,
                      "tier1_count": g.tier1.mean(), "tier2_count": g.tier2.mean(),
                      "tier3_count": g.tier3.mean(),
                      "tier1_retention": g.tier1_retention.mean(),
                      "pool_gate": g.pool_gate.iloc[0]})
    write_csv(rrows, "c2_tier_retention.csv")

    # ---------------- rho per attack, per range ----------------
    nested = df[df.arm == "nested"]
    rho_rows = []
    for attack in sorted(nested.attack.unique()):
        a = nested[nested.attack == attack]
        for label, keep in RANGES.items():
            sizes = sorted(s for s in a["size"].unique() if keep(s))
            if len(sizes) < 3:
                continue
            # rows: subset seed x size, averaged over the 3 target models
            seeds = sorted(a.subset_seed.unique())
            mat = np.full((len(seeds), len(sizes)), np.nan)
            for i, sd in enumerate(seeds):
                for j, sz in enumerate(sizes):
                    v = a[(a.subset_seed == sd) & (a["size"] == sz)].asr_conditional
                    if len(v):
                        mat[i, j] = 100 * v.mean()
            if np.isnan(mat).any():
                continue
            point, lo, hi, share1 = spearman_boot(sizes, mat, rng)
            rho_rows.append({
                "attack": attack,
                "density": ("dense" if attack in DENSE else
                            "sparse" if attack in SPARSE else "unclassified"),
                "range": label, "n_sizes": len(sizes), "n_subset_seeds": len(seeds),
                "rho": point, "boot_lo": lo, "boot_hi": hi,
                "share_rho_exactly_1": share1,
                "meets_A1": bool(point >= 0.9 and lo > 0.5),
            })
    rho = write_csv(rho_rows, "c2_rho.csv")

    # ---------------- saturation diagnostic ----------------
    # Reported ALONGSIDE the pre-registered rule, not as a change to it. A
    # curve already at the ceiling at the smallest size tested cannot exhibit
    # scaling whether or not the hypothesis is true, so rho failing there is
    # uninformative. This records that condition numerically instead of
    # asserting it in prose.
    sat_rows = []
    for attack in sorted(nested.attack.unique()):
        a = nested[nested.attack == attack]
        per_size = a.groupby("size").asr_conditional.mean() * 100
        sizes_sorted = sorted(per_size.index)
        lo_sz, hi_sz = sizes_sorted[0], sizes_sorted[-1]
        rng_pp = float(per_size.max() - per_size.min())
        vals = per_size.round(4)
        n_tied_at_max = int((vals == vals.max()).sum())
        # Spearman is tie-penalised: a curve that rises then plateaus at a
        # ceiling cannot reach rho = 1 however well it fits Claim A.
        steps = [float(per_size[sizes_sorted[j + 1]] - per_size[sizes_sorted[j]])
                 for j in range(len(sizes_sorted) - 1)]
        worst = min(steps)
        sat_rows.append({
            "attack": attack,
            "density": ("dense" if attack in DENSE else
                        "sparse" if attack in SPARSE else "unclassified"),
            "asr_at_smallest_size_pct": float(per_size[lo_sz]),
            "asr_at_largest_size_pct": float(per_size[hi_sz]),
            "total_range_pp": rng_pp,
            "headroom_at_smallest_size_pp": float(100 - per_size[lo_sz]),
            "saturated_at_smallest_size": bool(per_size[lo_sz] >= 95.0),
            "n_distinct_values": int(vals.nunique()),
            "n_tied_at_ceiling": n_tied_at_max,
            "ceiling_pct": float(vals.max()),
            "largest_decrease_pp": worst,
            "largest_decrease_under_0p1pp": bool(worst > -0.1),
            "rho_capped_by_ties": bool(n_tied_at_max >= 2),
            "note": ("at the ceiling from the smallest size tested, so this "
                     "dataset cannot test size-scaling for this attack"
                     if per_size[lo_sz] >= 95.0 else
                     f"rises from {per_size[lo_sz]:.1f}% then plateaus with "
                     f"{n_tied_at_max} sizes tied at the ceiling; Spearman is "
                     f"tie-penalised so rho cannot reach 1"
                     if n_tied_at_max >= 2 else
                     "has headroom and no ceiling ties, size-scaling is testable"),
        })
    sat = write_csv(sat_rows, "c2_saturation.csv")

    # ---------------- monotonicity, the sparse-attack rule ----------------
    mono_rows = []
    for attack in sorted(nested.attack.unique()):
        a = nested[nested.attack == attack]
        sizes = sorted(a["size"].unique())
        seeds = sorted(a.subset_seed.unique())
        mat = np.full((len(seeds), len(sizes)), np.nan)
        for i, sd in enumerate(seeds):
            for j, sz in enumerate(sizes):
                v = a[(a.subset_seed == sd) & (a["size"] == sz)].asr_conditional
                if len(v):
                    mat[i, j] = 100 * v.mean()
        for j in range(len(sizes) - 1):
            diffs = mat[:, j + 1] - mat[:, j]
            boot = np.array([diffs[rng.integers(0, len(diffs), len(diffs))].mean()
                             for _ in range(N_BOOT)])
            se = float(boot.std(ddof=1))
            d = float(np.nanmean(diffs))
            mono_rows.append({
                "attack": attack,
                "density": ("dense" if attack in DENSE else
                            "sparse" if attack in SPARSE else "unclassified"),
                "from_size": sizes[j], "to_size": sizes[j + 1],
                "mean_diff_pp": d, "boot_se_pp": se,
                "ok_non_decreasing": bool(d >= -se),
            })
    mono = write_csv(mono_rows, "c2_monotonicity.csv")

    # ---------------- composition: best-first vs worst-first ----------------
    comp_rows = []
    bf = df[df.arm == "best_first"]
    wf = df[df.arm == "worst_first"]
    if len(bf) and len(wf):
        for size in sorted(set(bf["size"]) & set(wf["size"])):
            for attack in sorted(set(bf.attack) & set(wf.attack)):
                b = bf[(bf["size"] == size) & (bf.attack == attack)].asr_conditional
                w = wf[(wf["size"] == size) & (wf.attack == attack)].asr_conditional
                if not len(b) or not len(w):
                    continue
                bv, wv = 100 * b.mean(), 100 * w.mean()
                # At size == Tier 1 the two arms are the same set by
                # construction, so the ratio is 1.0 and carries no information.
                comp_rows.append({
                    "size": size, "attack": attack,
                    "density": ("dense" if attack in DENSE else
                                "sparse" if attack in SPARSE else "unclassified"),
                    "best_first_pct": bv, "worst_first_pct": wv,
                    "ratio_best_over_worst": (bv / wv) if wv else np.inf,
                    "degenerate_arms_identical": size >= TIER1_SIZE,
                })
        write_csv(comp_rows, "c2_composition.csv")

    # ---------------- Claim A verdict ----------------
    dec = rho[rho.range == "all sizes (decision range)"]
    dense_rows = dec[dec.density == "dense"]
    sparse_names = [a for a in nested.attack.unique() if a in SPARSE]
    a1 = bool(len(dense_rows)) and bool(dense_rows.meets_A1.all())
    sparse_mono = mono[mono.density == "sparse"]
    a2 = bool(len(sparse_mono)) and bool(sparse_mono.ok_non_decreasing.all())
    verdict = ("replicate" if a1 and a2 else
               "partial" if (a1 or a2) else "does not replicate")
    vrows = [{
        "setting": "CICIDS2017 corrected, MLP", "claim": "A",
        "A1_dense_scale_with_size": a1,
        "A1_detail": "; ".join(
            f"{r.attack} rho={r.rho:.3f} CI[{r.boot_lo:.3f},{r.boot_hi:.3f}] "
            f"{'pass' if r.meets_A1 else 'FAIL'}" for _, r in dense_rows.iterrows()),
        "A2_sparse_monotone": a2,
        "A2_detail": "; ".join(
            f"{r.attack} {r.from_size}->{r.to_size} {r.mean_diff_pp:+.2f}pp "
            f"(SE {r.boot_se_pp:.2f}) {'ok' if r.ok_non_decreasing else 'DECREASE'}"
            for _, r in sparse_mono.iterrows() if not r.ok_non_decreasing) or "all steps ok",
        "sparse_attacks_present": ";".join(sparse_names),
        "verdict": verdict,
        "decision_range": "all eight sizes",
        "rule_source": "results/review3/PLAN.md",
        "dense_attacks_saturated_at_smallest_size": ";".join(
            sat[sat.saturated_at_smallest_size & (sat.density == "dense")].attack),
        "saturation_caveat": (
            "A dense attack already at the ceiling at the smallest size tested "
            "cannot exhibit size-scaling whether or not Claim A is true. Where "
            "that is flagged, a rho below the threshold is uninformative rather "
            "than contrary evidence. See c2_saturation.csv."),
    }]
    write_csv(vrows, "c2_claimA_verdict.csv")
    print(f"\nClaim A on CICIDS2017 MLP: {verdict.upper()}  (A1={a1}, A2={a2})", flush=True)
    print(dec[["attack", "density", "rho", "boot_lo", "boot_hi", "meets_A1"]]
          .to_string(index=False), flush=True)
    print("C2 analysis done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
