"""Random Forest IDS backend."""

from pathlib import Path

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

from adversim.models.base import IDSModel


class RandomForestIDS(IDSModel):
    """Random Forest classifier for network intrusion detection.

    Wraps sklearn's RandomForestClassifier with the standard IDSModel interface.
    Expected accuracy on NSL-KDD: ~98%.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int | None = None,
        min_samples_leaf: int = 2,
        random_state: int = 42,
    ):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=-1,
        )
        self._is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)
        self._is_fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X).astype(np.int32)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        proba = self.model.predict_proba(X)
        # Return probability of attack class (index 1)
        if proba.shape[1] == 2:
            return proba[:, 1].astype(np.float32)
        return proba.astype(np.float32)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)

    def load(self, path: str | Path) -> None:
        self.model = joblib.load(path)
        self._is_fitted = True

    @property
    def name(self) -> str:
        return "rf"

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        """Convenience method to compute accuracy and classification report."""
        preds = self.predict(X)
        acc = accuracy_score(y, preds)
        report = classification_report(y, preds, output_dict=True)
        return {"accuracy": acc, "report": report}

    def get_art_classifier(self):
        """Return the ART wrapper for this sklearn classifier.

        Uses SklearnClassifier which works with any sklearn estimator,
        including tree-based models that don't have native gradients.
        ZOO/HopSkipJump can still attack these via zeroth-order estimation.
        """
        from art.estimators.classification import SklearnClassifier
        return SklearnClassifier(model=self.model, clip_values=(0.0, 1.0))
