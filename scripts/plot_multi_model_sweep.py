"""Part 1 -- banded nested-arm figure across 3 target models.

Does not touch results/figures/ratio_sweep.png (the existing single-model
4-panel figure) -- saves alongside it as a new file, per this project's
standing convention of reporting new numbers beside existing figures rather
than overwriting them.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("results/multi_model_nested_sweep.csv")
SIZES = [4, 8, 12, 16, 24, 32, 48]
ATTACKS = ["fgsm", "pgd", "jsma", "nes"]
MODELS = [0, 1, 2]
COLORS = {0: "#1f77b4", 1: "#ff7f0e", 2: "#2ca02c"}

fig, axes = plt.subplots(2, 2, figsize=(11, 9))
axes = axes.flatten()

for ax, attack in zip(axes, ATTACKS):
    per_model_means = []
    for model in MODELS:
        sub = df[(df.target_seed == model) & (df.attack == attack)]
        g = sub.groupby("size")["asr_conditional"].mean().reindex(SIZES) * 100
        per_model_means.append(g.values)
        ax.plot(SIZES, g.values, marker="o", color=COLORS[model], alpha=0.85,
                linewidth=1.5, markersize=4, label=f"target seed {model}")

    per_model_means = np.array(per_model_means)  # (3, 7)
    band_min = per_model_means.min(axis=0)
    band_max = per_model_means.max(axis=0)
    ax.fill_between(SIZES, band_min, band_max, color="gray", alpha=0.2,
                     label="across-model range" if attack == "fgsm" else None)

    ax.set_title(attack.upper())
    ax.set_xlabel("mask size")
    ax.set_ylabel("conditional ASR %")
    ax.grid(alpha=0.3)
    if attack == "fgsm":
        ax.legend(fontsize=8, loc="upper left")

fig.suptitle("Nested arm, 3 independently trained target models "
              "(NSL-KDD random, MLP)", fontsize=13)
plt.tight_layout()
out = "results/figures/multi_model_nested_sweep.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
print(f"saved {out}")
