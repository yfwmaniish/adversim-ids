"""Report generation — CSV export and summary statistics."""

from pathlib import Path

import pandas as pd


def load_results(path: str | Path = "results/benchmark_latest.csv") -> pd.DataFrame:
    """Load benchmark results from CSV."""
    return pd.read_csv(path)


def print_summary(df: pd.DataFrame) -> None:
    """Print a formatted summary of benchmark results to console."""
    print("\n" + "=" * 70)
    print("  ADVERSIM IDS — BENCHMARK RESULTS SUMMARY")
    print("=" * 70)

    for _, row in df.iterrows():
        print(f"\n  Attack: {row['attack']:>8s} | Model: {row['model']:>5s}")
        print(f"    ASR:  {row['asr']:.2%}")
        print(f"    L2:   {row['l2_mean']:.6f}")
        print(f"    Linf: {row['linf_mean']:.6f}")

        # Print transfer scores if present
        transfer_cols = [c for c in df.columns if c.startswith("transfer_")]
        for tc in transfer_cols:
            model_name = tc.replace("transfer_", "")
            print(f"    Transfer → {model_name}: {row[tc]:.2%}")

    print("\n" + "=" * 70)

    # Best attack
    best = df.loc[df["asr"].idxmax()]
    print(f"\n  Best attack: {best['attack']} (ASR: {best['asr']:.2%})")

    # Summary statistics
    print(f"\n  Mean ASR across all attacks: {df['asr'].mean():.2%}")
    print(f"  Mean L2 perturbation:       {df['l2_mean'].mean():.6f}")
    print(f"  Mean Linf perturbation:     {df['linf_mean'].mean():.6f}")
    print("=" * 70 + "\n")
