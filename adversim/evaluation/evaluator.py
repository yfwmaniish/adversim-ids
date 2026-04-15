"""Full benchmark evaluator — runs all attacks against all models."""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from adversim.models.base import IDSModel
from adversim.attacks.base import BaseAttack
from adversim.evaluation.metrics import (
    attack_success_rate,
    perturbation_distance,
    transferability_score,
    feature_importance_shift,
)


class Evaluator:
    """Orchestrates benchmarking across attacks, models, and datasets.

    Produces a DataFrame with comprehensive metrics and saves to CSV.
    """

    def __init__(self, output_dir: str | Path = "results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run_full_benchmark(
        self,
        attacks: list[BaseAttack],
        X_test_attacks: np.ndarray,
        primary_model: IDSModel,
        transfer_models: list[IDSModel] | None = None,
        feature_names: list[str] | None = None,
        n_samples: int = 500,
    ) -> pd.DataFrame:
        """Run all attacks and compute all metrics.

        Args:
            attacks: List of attack instances to evaluate.
            X_test_attacks: Attack samples from test set. Shape: (N, n_features).
            primary_model: The model attacks were generated against.
            transfer_models: Other models for transferability testing.
            feature_names: Feature names for importance analysis.
            n_samples: Number of samples to use (subsample if X is large).

        Returns:
            DataFrame with one row per attack, containing all metrics.
        """
        # Subsample if needed
        if len(X_test_attacks) > n_samples:
            idx = np.random.RandomState(42).choice(
                len(X_test_attacks), n_samples, replace=False
            )
            X = X_test_attacks[idx]
        else:
            X = X_test_attacks

        results = []

        for attack in attacks:
            print(f"\n{'='*60}")
            print(f"Running attack: {attack.name}")
            print(f"{'='*60}")

            X_adv = attack.generate(X)

            asr = attack_success_rate(primary_model, X_adv)
            l2 = perturbation_distance(X, X_adv, norm="l2")
            linf = perturbation_distance(X, X_adv, norm="linf")

            row = {
                "attack": attack.name,
                "model": primary_model.name,
                "asr": round(asr, 4),
                "l2_mean": round(l2, 6),
                "linf_mean": round(linf, 6),
                "n_samples": len(X),
            }

            # Transferability
            if transfer_models:
                for tm in transfer_models:
                    ts = transferability_score(X_adv, tm)
                    row[f"transfer_{tm.name}"] = round(ts, 4)

            # Top changed features
            top_feats = feature_importance_shift(X, X_adv, feature_names)
            row["top_features"] = str(
                [(f, round(v, 4)) for f, v in top_feats[:5]]
            )

            results.append(row)
            print(f"  ASR: {asr:.2%}  L2: {l2:.4f}  Linf: {linf:.4f}")

        df = pd.DataFrame(results)

        # Save to CSV
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = self.output_dir / f"benchmark_{timestamp}.csv"
        df.to_csv(csv_path, index=False)
        print(f"\nResults saved to {csv_path}")

        # Also save as "latest"
        latest_path = self.output_dir / "benchmark_latest.csv"
        df.to_csv(latest_path, index=False)

        return df
