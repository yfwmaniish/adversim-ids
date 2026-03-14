"""Abstract base class for IDS model backends."""

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class IDSModel(ABC):
    """Common interface for all IDS model backends.

    Every IDS model must implement fit, predict, and predict_proba.
    This enables swapping models with zero changes to the attack/gym code.
    """

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train the model on feature matrix X and binary labels y."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary predictions: 0=benign, 1=attack."""

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probability of attack class. Shape: (N,) or (N, 2)."""

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Serialize model to disk."""

    @abstractmethod
    def load(self, path: str | Path) -> None:
        """Load model from disk."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short model identifier (e.g. 'rf', 'mlp')."""
