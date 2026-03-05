"""Abstract base class for dataset loaders."""

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class BaseDataset(ABC):
    """Base interface for all network intrusion detection datasets.

    Subclasses must implement load_and_preprocess() and the property accessors.
    Call load_and_preprocess() once, then access the cached arrays via properties.
    """

    def __init__(self, data_root: Path | str = "Datasets"):
        self.data_root = Path(data_root)
        self._X_train: np.ndarray | None = None
        self._X_test: np.ndarray | None = None
        self._y_train: np.ndarray | None = None
        self._y_test: np.ndarray | None = None
        self._feature_mask: np.ndarray | None = None
        self._feature_names_list: list[str] | None = None

    @abstractmethod
    def load_and_preprocess(self) -> None:
        """Load raw data, preprocess, and populate internal arrays.

        After calling this method, X_train, X_test, y_train, y_test,
        and feature_mask should all be populated.
        """

    @property
    def X_train(self) -> np.ndarray:
        if self._X_train is None:
            raise RuntimeError("Call load_and_preprocess() first.")
        return self._X_train

    @property
    def X_test(self) -> np.ndarray:
        if self._X_test is None:
            raise RuntimeError("Call load_and_preprocess() first.")
        return self._X_test

    @property
    def y_train(self) -> np.ndarray:
        if self._y_train is None:
            raise RuntimeError("Call load_and_preprocess() first.")
        return self._y_train

    @property
    def y_test(self) -> np.ndarray:
        if self._y_test is None:
            raise RuntimeError("Call load_and_preprocess() first.")
        return self._y_test

    @property
    def feature_mask(self) -> np.ndarray:
        """Boolean array — True for mutable features, False for immutable."""
        if self._feature_mask is None:
            raise RuntimeError("Call load_and_preprocess() first.")
        return self._feature_mask

    @property
    @abstractmethod
    def feature_names(self) -> list[str]:
        """Human-readable feature names after preprocessing."""

    @property
    @abstractmethod
    def mutable_feature_names(self) -> list[str]:
        """Names of features that can be perturbed during attacks."""

    @property
    def n_features(self) -> int:
        return self.X_train.shape[1]

    @property
    def n_mutable(self) -> int:
        return int(self.feature_mask.sum())

    def save_processed(self, output_dir: Path | str) -> None:
        """Save preprocessed arrays to disk for caching."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / "X_train.npy", self.X_train)
        np.save(output_dir / "X_test.npy", self.X_test)
        np.save(output_dir / "y_train.npy", self.y_train)
        np.save(output_dir / "y_test.npy", self.y_test)
        np.save(output_dir / "feature_mask.npy", self.feature_mask)

    def load_processed(self, output_dir: Path | str) -> bool:
        """Load cached preprocessed arrays. Returns True if found."""
        output_dir = Path(output_dir)
        required = ["X_train.npy", "X_test.npy", "y_train.npy", "y_test.npy", "feature_mask.npy"]
        if not all((output_dir / f).exists() for f in required):
            return False
        self._X_train = np.load(output_dir / "X_train.npy")
        self._X_test = np.load(output_dir / "X_test.npy")
        self._y_train = np.load(output_dir / "y_train.npy")
        self._y_test = np.load(output_dir / "y_test.npy")
        self._feature_mask = np.load(output_dir / "feature_mask.npy")
        return True
