"""Evaluation metrics for adversarial attacks on IDS."""

import numpy as np

from adversim.models.base import IDSModel


def attack_success_rate(model: IDSModel, X_adv: np.ndarray) -> float:
    """Fraction of adversarial samples classified as benign (evasion rate)."""
    preds = model.predict(X_adv)
    return float(np.mean(preds == 0))


def perturbation_distance(
    X_orig: np.ndarray, X_adv: np.ndarray, norm: str = "l2"
) -> float:
    """Mean perturbation distance between original and adversarial samples."""
    diff = X_adv - X_orig
    if norm == "l2":
        return float(np.mean(np.linalg.norm(diff, axis=1)))
    elif norm == "linf":
        return float(np.mean(np.max(np.abs(diff), axis=1)))
    else:
        raise ValueError(f"Unknown norm: {norm}. Use 'l2' or 'linf'.")


def transferability_score(
    X_adv: np.ndarray, target_model: IDSModel
) -> float:
    """Does adversarial example generated for one model fool another?

    Returns the evasion rate on the target model.
    """
    preds = target_model.predict(X_adv)
    return float(np.mean(preds == 0))


def feature_importance_shift(
    X_orig: np.ndarray, X_adv: np.ndarray, feature_names: list[str] | None = None
) -> list[tuple[int | str, float]]:
    """Rank features by mean absolute perturbation (most changed first).

    Returns list of (feature_index_or_name, mean_abs_delta) sorted descending.
    """
    diff = np.abs(X_adv - X_orig)
    mean_change = diff.mean(axis=0)
    indices = np.argsort(mean_change)[::-1]

    results = []
    for idx in indices[:20]:  # Top 20
        key = feature_names[idx] if feature_names else int(idx)
        results.append((key, float(mean_change[idx])))
    return results
