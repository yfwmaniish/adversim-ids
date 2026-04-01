"""NES — Natural Evolution Strategies attack (custom implementation)."""

import numpy as np

from adversim.attacks.base import BaseAttack
from adversim.models.base import IDSModel
from adversim.gym_env.constraints import FeatureConstraints


class NESAttack(BaseAttack):
    """Black-box gradient-free attack using Natural Evolution Strategies.

    Estimates gradient direction by evaluating the model on random
    perturbations around the current point. No model internals needed.

    This is a custom implementation (~60 lines of core logic).
    """

    def __init__(
        self,
        ids_model: IDSModel,
        constraints: FeatureConstraints,
        sigma: float = 0.01,
        lr: float = 0.01,
        iterations: int = 100,
        n_samples: int = 50,
    ):
        super().__init__(ids_model, constraints)
        self.sigma = sigma
        self.lr = lr
        self.iterations = iterations
        self.n_samples = n_samples

    def _estimate_gradient(self, x: np.ndarray) -> np.ndarray:
        """Estimate gradient for a single sample using batched NES."""
        n_features = x.shape[0]

        # Generate all noise vectors at once
        noise = np.random.randn(self.n_samples, n_features).astype(np.float32)

        # Build batched perturbations: (2 * n_samples, n_features)
        x_plus = x + self.sigma * noise   # (n_samples, n_features)
        x_minus = x - self.sigma * noise  # (n_samples, n_features)

        # Batch model queries — single call instead of 2*n_samples calls
        scores_plus = self.ids_model.predict_proba(x_plus)    # (n_samples,)
        scores_minus = self.ids_model.predict_proba(x_minus)  # (n_samples,)

        # Vectorized gradient estimate
        score_diff = (scores_plus - scores_minus).reshape(-1, 1)  # (n_samples, 1)
        grad = (score_diff * noise).mean(axis=0)  # (n_features,)
        grad /= (2.0 * self.sigma)

        return grad

    def _attack_single(self, x: np.ndarray) -> np.ndarray:
        """Run NES attack on a single sample."""
        x_adv = x.copy()

        for _ in range(self.iterations):
            grad = self._estimate_gradient(x_adv)
            # Move in negative gradient direction to reduce attack confidence
            delta = -self.lr * grad
            x_adv = self.constraints.apply(x_adv, delta)

            # Early stop if already evading
            if self.ids_model.predict(x_adv.reshape(1, -1))[0] == 0:
                break

        return x_adv

    def generate(self, X: np.ndarray) -> np.ndarray:
        X_adv = np.zeros_like(X)
        for i in range(len(X)):
            X_adv[i] = self._attack_single(X[i])
            if (i + 1) % 10 == 0:
                print(f"  NES: {i+1}/{len(X)} samples processed")
        return X_adv.astype(np.float32)

    @property
    def name(self) -> str:
        return "nes"
