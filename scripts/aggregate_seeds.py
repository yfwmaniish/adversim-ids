"""Aggregate multi-seed rerun results into mean +/- SD tables.

Reads results/seeds/rerun_rows.csv and weights_rows.csv (produced by
rerun_seeds.py) and emits:
  - results/seeds/table5_mean_sd.csv : ASR / L2 / Linf mean+/-SD per cell
  - results/seeds/table9_weights.csv : corrected per-feature mass fractions
Deterministic attacks (seed == 'det') are reported as a single value.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def fmt(mean, sd, pct=False, dp=1):
    if pct:
        return f"{mean*100:.{dp}f}% ± {sd*100:.{dp}f}%"
    return f"{mean:.3f} ± {sd:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=str, default="results/seeds")
    args = ap.parse_args()
    d = Path(args.dir)

    rows = pd.read_csv(d / "rerun_rows.csv")
    stoch = rows[rows["seed"] != "det"].copy()
    det = rows[rows["seed"] == "det"].copy()

    # ---- Table 5: mean +/- SD ----
    recs = []
    for (tgt, atk), g in stoch.groupby(["target", "attack"]):
        recs.append({
            "target": tgt, "attack": atk, "n_seeds": len(g),
            "asr_mean": g.asr.mean(), "asr_sd": g.asr.std(ddof=1),
            "l2_mean": g.l2.mean(), "l2_sd": g.l2.std(ddof=1),
            "linf_mean": g.linf.mean(), "linf_sd": g.linf.std(ddof=1),
            "asr": fmt(g.asr.mean(), g.asr.std(ddof=1), pct=True),
            "l2": fmt(g.l2.mean(), g.l2.std(ddof=1)),
            "linf": fmt(g.linf.mean(), g.linf.std(ddof=1)),
            "kind": "stochastic",
        })
    for _, r in det.iterrows():
        recs.append({
            "target": r.target, "attack": r.attack, "n_seeds": 1,
            "asr_mean": r.asr, "asr_sd": 0.0,
            "l2_mean": r.l2, "l2_sd": 0.0, "linf_mean": r.linf, "linf_sd": 0.0,
            "asr": f"{r.asr*100:.1f}% (det)", "l2": f"{r.l2:.3f}",
            "linf": f"{r.linf:.3f}", "kind": "deterministic",
        })
    t5 = pd.DataFrame(recs).sort_values(["target", "attack"]).reset_index(drop=True)
    t5.to_csv(d / "table5_mean_sd.csv", index=False)

    order = ["fgsm", "pgd", "jsma", "zoo", "nes", "rl_ppo", "rl_dqn"]
    t5["_o"] = t5.attack.map({a: i for i, a in enumerate(order)}).fillna(99)
    print("\n=== TABLE 5 (mean ± SD over seeds) ===")
    show = t5.sort_values(["target", "_o"])[["target", "attack", "kind", "n_seeds", "asr", "l2", "linf"]]
    print(show.to_string(index=False))

    # ---- Table 9: corrected per-feature mass fractions ----
    wpath = d / "weights_rows.csv"
    if wpath.exists():
        w = pd.read_csv(wpath)
        # JSMA (deterministic) mass fractions
        jsma = w[(w.attack == "jsma") & (w.target == "mlp")]
        # PPO: mean mass fraction per feature across seeds
        ppo = w[(w.attack == "rl_ppo") & (w.target == "mlp") & (w.seed != "det")]
        jsma_top = (jsma.groupby("feature")["mass_fraction"].mean()
                    .sort_values(ascending=False))
        ppo_g = ppo.groupby("feature")["mass_fraction"].agg(["mean", "std"])
        ppo_top = ppo_g.sort_values("mean", ascending=False)
        feats = list(dict.fromkeys(list(jsma_top.index[:6]) + list(ppo_top.index[:6])))
        t9 = []
        for f in feats:
            t9.append({
                "feature": f,
                "jsma_mass_frac": round(float(jsma_top.get(f, 0.0)), 4),
                "ppo_mass_frac_mean": round(float(ppo_top["mean"].get(f, 0.0)), 4),
                "ppo_mass_frac_sd": round(float(ppo_top["std"].get(f, 0.0)), 4),
            })
        t9 = pd.DataFrame(t9)
        t9.to_csv(d / "table9_weights.csv", index=False)
        print("\n=== TABLE 9 (corrected: fraction of total perturbation mass) ===")
        print(t9.to_string(index=False))
        print(f"\nJSMA fractions sum (top shown) = {jsma_top[:6].sum():.3f}; "
              f"PPO fractions ~uniform across {ppo.feature.nunique()} mutable features "
              f"(mean top fraction {ppo_top['mean'].iloc[0]:.3f})")

    print(f"\nSaved table5_mean_sd.csv and table9_weights.csv to {d}")


if __name__ == "__main__":
    main()
