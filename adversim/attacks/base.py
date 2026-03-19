"""Abstract base class for adversarial attacks."""

from abc import ABC, abstractmethod

import numpy as np

from adversim.models.base import IDSModel
from adversim.gym_env.constraints import FeatureConstraints


class BaseAttack(ABC):
    """Common interface for all adversarial attacks against IDS models.

    Every attack takes an IDS model and constraint info, generates
    adversarial examples, and can compute attack success rate.
    """

    def __init__(self, ids_model: IDSModel, constraints: FeatureConstraints):
        self.ids_model = ids_model
        self.constraints = constraints

    @abstractmethod
    def generate(self, X: np.ndarray) -> np.ndarray:
        """Generate adversarial examples for input X (attack samples only).

        Args:
            X: Original attack samples. Shape: (N, n_features).

        Returns:
            Adversarial examples with constraint mask applied. Same shape as X.
        """

    def attack_success_rate(self, X_orig: np.ndarray, X_adv: np.ndarray) -> float:
        """Compute evasion rate — fraction classified as benign.

        Args:
            X_orig: Original attack samples (for reference).
            X_adv: Adversarial examples.

        Returns:
            Float between 0 and 1 — higher means more successful evasion.
        """
        preds = self.ids_model.predict(X_adv)
        return float(np.mean(preds == 0))

    def perturbation_stats(
        self, X_orig: np.ndarray, X_adv: np.ndarray
    ) -> dict:
        """Compute perturbation distance metrics."""
        diff = X_adv - X_orig
        l2 = np.mean(np.linalg.norm(diff, axis=1))
        linf = np.mean(np.max(np.abs(diff), axis=1))
        return {"l2_mean": float(l2), "linf_mean": float(linf)}

    @property
    @abstractmethod
    def name(self) -> str:
        """Short attack identifier."""
