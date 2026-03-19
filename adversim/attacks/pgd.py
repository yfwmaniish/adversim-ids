"""PGD — Projected Gradient Descent attack."""

import numpy as np
from art.attacks.evasion import ProjectedGradientDescent

from adversim.attacks.base import BaseAttack
from adversim.models.mlp import MLPIDS
from adversim.gym_env.constraints import FeatureConstraints


class PGDAttack(BaseAttack):
    """White-box iterative gradient attack using PGD via IBM ART.

    Stronger than FGSM — iteratively refines perturbation with projection.
    """

    def __init__(
        self,
        ids_model: MLPIDS,
        constraints: FeatureConstraints,
        eps: float = 0.1,
        eps_step: float = 0.01,
        max_iter: int = 100,
        targeted: bool = False,
    ):
        super().__init__(ids_model, constraints)
        self.eps = eps
        self.max_iter = max_iter

        art_classifier = ids_model.get_art_classifier()
        self.attack = ProjectedGradientDescent(
            estimator=art_classifier,
            eps=eps,
            eps_step=eps_step,
            max_iter=max_iter,
            targeted=targeted,
        )

    def generate(self, X: np.ndarray) -> np.ndarray:
        X_adv = self.attack.generate(x=X.astype(np.float32))
        delta = X_adv - X
        X_adv = self.constraints.apply(X, delta)
        return X_adv.astype(np.float32)

    @property
    def name(self) -> str:
        return "pgd"
