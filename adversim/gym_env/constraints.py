"""Feature constraint enforcement for adversarial attacks."""

import numpy as np


def apply_constraint_mask(
    x_orig: np.ndarray,
    delta: np.ndarray,
    mask: np.ndarray,
    x_min: np.ndarray | float = 0.0,
    x_max: np.ndarray | float = 1.0,
) -> np.ndarray:
    """Apply constraint mask to perturbation and clip to valid range.

    This is the core novelty of AdverSim — enforcing that only
    semantically-valid features are perturbed during attacks.

    Args:
        x_orig: Original feature vector(s). Shape: (n_features,) or (N, n_features).
        delta: Perturbation vector. Same shape as x_orig.
        mask: Boolean mask — True for mutable features. Shape: (n_features,).
        x_min: Minimum valid feature values.
        x_max: Maximum valid feature values.

    Returns:
        Perturbed feature vector(s) with immutable features unchanged.
    """
    bmask = mask.astype(bool)
    masked_delta = delta * bmask.astype(delta.dtype)
    x_perturbed = x_orig + masked_delta
    x_perturbed = np.clip(x_perturbed, x_min, x_max)
    # Clipping to [x_min, x_max] can move immutable features whose *original*
    # value already lies outside that range (e.g. a MinMaxScaler fit on train
    # can map some test values slightly <0 or >1). That would silently violate
    # the constraint, so restore immutable features to their exact originals.
    x_perturbed = np.where(bmask, x_perturbed, x_orig)
    # Invariant enforced by AdverSim: immutable features are never perturbed.
    assert np.array_equal(
        np.asarray(x_perturbed)[..., ~bmask], np.asarray(x_orig)[..., ~bmask]
    ), "constraint violation: immutable features changed"
    return x_perturbed


class FeatureConstraints:
    """Holds constraint information for a dataset.

    Bundles the mutable feature mask with min/max bounds for clipping.
    """

    def __init__(
        self,
        mask: np.ndarray,
        x_min: np.ndarray | float = 0.0,
        x_max: np.ndarray | float = 1.0,
    ):
        self.mask = mask.astype(bool)
        self.x_min = x_min
        self.x_max = x_max
        self.n_mutable = int(mask.sum())
        self.mutable_indices = np.where(mask)[0]

    def apply(self, x_orig: np.ndarray, delta: np.ndarray) -> np.ndarray:
        return apply_constraint_mask(x_orig, delta, self.mask, self.x_min, self.x_max)

    def expand_action(self, action: np.ndarray, n_features: int) -> np.ndarray:
        """Expand a compact action (only mutable features) to full feature space.

        Args:
            action: Perturbation values for mutable features only. Shape: (n_mutable,).
            n_features: Total number of features.

        Returns:
            Full perturbation vector with zeros for immutable features.
        """
        delta = np.zeros(n_features, dtype=action.dtype)
        delta[self.mutable_indices] = action
        return delta
