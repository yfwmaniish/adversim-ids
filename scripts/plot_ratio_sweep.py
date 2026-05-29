"""Regenerates results/figures/ratio_sweep.png (Fig 1) -- the original
4-panel single-model mutable-ratio sweep figure (random / nested /
best-first / worst-first), x-axis = mutable feature ratio (%).

Reconstructed script: no generating script existed in the repo for this
figure (found during a verification pass, 2026-08-13) -- the committed PNG
predates git tracking of results/ entirely (first appears in the earliest
"track results/" commit) and its original generating code was never saved.
This script was built to match the committed image's layout, titles and
data source as closely as possible from the image itself and the CSVs it
must have been built from (raw ASR, not conditional -- confirmed by
matching the committed figure's plotted JSMA/size-48 value, ~28.8%, against
results/ratio_sweep_nested_clean.csv's `asr` column, 28.82%, not
`asr_conditional`, 28.96%). Verified to reproduce every data point and
curve shape of the original committed image before being adopted as the
official generator (see the verification note in the commit this script
was added in).

Uses the same 5-seed single-model sweep data as
results/RATIO_SWEEP.md's tables (ratio_sweep_{random,nested_clean,best,
worst}.csv) -- NOT the multi-model data.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ATTACKS = ["fgsm", "pgd", "jsma", "nes"]
COLORS = {"fgsm": "#1f77b4", "pgd": "#ff7f0e", "jsma": "#2ca02c", "nes": "#d62728"}
PANELS = [
    ("random", "results/ratio_sweep_random.csv", "random (primary, unnested)"),
    ("nested", "results/ratio_sweep_nested_clean.csv", "nested (isolates size from composition)"),
    ("best_first", "results/ratio_sweep_best.csv", "best-first (upper bound)"),
    ("worst_first", "results/ratio_sweep_worst.csv", "worst-first (lower bound)"),
]
NSLKDD_RATIO = 16 / 122 * 100
CICIDS_CORR_RATIO = 22 / 82 * 100

fig, axes = plt.subplots(1, 4, figsize=(19, 4.2), sharey=True)

for ax, (arm, path, title) in zip(axes, PANELS):
    df = pd.read_csv(path)
    for attack in ATTACKS:
        sub = df[df.attack == attack]
        agg = sub.groupby("ratio")["asr"].agg(["mean", "std"]).reset_index()
        agg = agg.sort_values("ratio")
        ax.errorbar(agg["ratio"] * 100, agg["mean"] * 100, yerr=agg["std"] * 100,
                    marker="o", markersize=4, capsize=3, color=COLORS[attack],
                    label=attack.upper())
    ax.axvline(NSLKDD_RATIO, color="gray", linestyle=":", linewidth=1,
               label="NSL-KDD (13.1%)" if arm == "random" else None)
    ax.axvline(CICIDS_CORR_RATIO, color="gray", linestyle="--", linewidth=1,
               label="CICIDS2017-corr (26.8%)" if arm == "random" else None)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("mutable feature ratio (%)")
    ax.grid(alpha=0.3)

axes[0].set_ylabel("ASR (%)")
axes[0].legend(fontsize=8, loc="upper left")

fig.suptitle("AdverSim mutable-ratio sweep -- NSL-KDD, MLP, 5 seeds per cell "
              "(nested arm added)", fontsize=12)
plt.tight_layout()
fig.savefig("results/figures/ratio_sweep.png", dpi=130, bbox_inches="tight")
print("saved results/figures/ratio_sweep.png")
