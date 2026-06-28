"""Part 1 -- query-budget vs. ASR figure."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("results/query_budget_raw.csv")
fig, ax = plt.subplots(figsize=(9, 6))

colors = {"random": "#1f77b4", "official": "#d62728"}
for split in ["random", "official"]:
    sub = df[df.split == split]
    agg = sub.groupby("budget")["asr_conditional"].agg(["mean", "std"]).reset_index()
    agg = agg.sort_values("budget")
    ax.errorbar(agg["budget"], agg["mean"] * 100, yerr=agg["std"] * 100,
                marker="o", capsize=4, color=colors[split], label=f"{split} split")
    floor = sub["no_attack_floor_cond"].iloc[0] * 100
    ax.axhline(floor, color=colors[split], linestyle=":", alpha=0.5,
               label=f"{split} no_attack floor ({floor:.1f}%)")

ax.set_xscale("log")
ax.set_xlabel("PPO training query budget (total_timesteps, log scale)")
ax.set_ylabel("conditional ASR % (mean ± SD, 5 seeds)")
ax.set_title("PPO vs. MLP: query-budget characterisation (NSL-KDD, both protocols)")
ax.grid(alpha=0.3)
ax.legend(fontsize=9, loc="upper left")
ax.set_ylim(-5, 105)
plt.tight_layout()
fig.savefig("results/figures/query_budget.png", dpi=130, bbox_inches="tight")
print("saved results/figures/query_budget.png")
