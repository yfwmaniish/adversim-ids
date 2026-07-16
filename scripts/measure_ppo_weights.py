"""Table 9 PPO feature weights against the PINNED MLP (NSL-KDD).

Per-feature share of total perturbation mass (|delta| per feature, normalized to
sum to 100% across mutable features), mean +/- SD over the same seeds as Table 5.
Reads the per-seed weights produced by the pinned rerun (no retraining).
"""

from pathlib import Path
import pandas as pd

SRC = Path("results/seeds_pinned/weights_rows.csv")
ROWS = ["num_root", "num_access_files", "su_attempted", "logged_in", "land"]


def main():
    w = pd.read_csv(SRC)
    ppo = w[(w.attack == "rl_ppo") & (w.target == "mlp") & (w.seed != "det")]
    n_seeds = ppo.seed.nunique()
    g = ppo.groupby("feature")["mass_fraction"].agg(["mean", "std"])
    print(f"PPO feature weights vs pinned MLP (NSL-KDD), mean +/- SD over {n_seeds} seeds\n")
    print(f"{'feature':18s}{'PPO_weight (mean ± SD)'}")
    for f in ROWS:
        if f in g.index:
            m, s = g.loc[f, "mean"], g.loc[f, "std"]
            print(f"{f:18s}{m*100:.1f}% ± {s*100:.1f}%")
        else:
            print(f"{f:18s}—")


if __name__ == "__main__":
    main()
