"""Matplotlib visualizations for benchmark results."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


def plot_asr_comparison(
    df: pd.DataFrame, output_dir: str | Path = "results/plots"
) -> Path:
    """Bar chart comparing Attack Success Rate across attacks."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=df, x="attack", y="asr", hue="model", ax=ax, palette="viridis")
    ax.set_title("Attack Success Rate (ASR) Comparison", fontsize=14, fontweight="bold")
    ax.set_xlabel("Attack Method", fontsize=12)
    ax.set_ylabel("Attack Success Rate", fontsize=12)
    ax.set_ylim(0, 1)
    ax.axhline(y=0.5, color="red", linestyle="--", alpha=0.3, label="50% baseline")
    ax.legend(title="IDS Model")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=9)

    plt.tight_layout()
    path = output_dir / "asr_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved: {path}")
    return path


def plot_perturbation_heatmap(
    X_orig: np.ndarray,
    X_adv: np.ndarray,
    feature_names: list[str] | None = None,
    attack_name: str = "attack",
    output_dir: str | Path = "results/plots",
) -> Path:
    """Heatmap showing average feature perturbation magnitudes."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    diff = np.abs(X_adv - X_orig).mean(axis=0)

    # Only show top 30 most-changed features
    top_idx = np.argsort(diff)[-30:][::-1]
    top_diff = diff[top_idx].reshape(1, -1)

    if feature_names:
        labels = [feature_names[i] for i in top_idx]
    else:
        labels = [f"feat_{i}" for i in top_idx]

    fig, ax = plt.subplots(figsize=(14, 3))
    sns.heatmap(
        top_diff, xticklabels=labels, yticklabels=[attack_name],
        cmap="YlOrRd", ax=ax, annot=True, fmt=".3f", cbar_kws={"label": "Mean |Δ|"},
    )
    ax.set_title(f"Feature Perturbation Heatmap — {attack_name}", fontsize=12)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.tight_layout()

    path = output_dir / f"heatmap_{attack_name}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved: {path}")
    return path


def plot_transferability_matrix(
    df: pd.DataFrame, output_dir: str | Path = "results/plots"
) -> Path:
    """Matrix heatmap showing attack transferability across models."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find transfer columns
    transfer_cols = [c for c in df.columns if c.startswith("transfer_")]
    if not transfer_cols:
        print("  No transferability data found, skipping matrix plot.")
        return Path()

    attacks = df["attack"].tolist()
    matrix_data = df[transfer_cols].values

    col_labels = [c.replace("transfer_", "") for c in transfer_cols]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        matrix_data, xticklabels=col_labels, yticklabels=attacks,
        cmap="RdYlGn", ax=ax, annot=True, fmt=".2f",
        vmin=0, vmax=1, cbar_kws={"label": "Evasion Rate"},
    )
    ax.set_title("Attack Transferability Matrix", fontsize=14, fontweight="bold")
    ax.set_xlabel("Target Model", fontsize=12)
    ax.set_ylabel("Attack", fontsize=12)
    plt.tight_layout()

    path = output_dir / "transferability_matrix.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved: {path}")
    return path


def generate_all_plots(df: pd.DataFrame, output_dir: str | Path = "results/plots"):
    """Generate all standard benchmark plots."""
    plot_asr_comparison(df, output_dir)
    plot_transferability_matrix(df, output_dir)
