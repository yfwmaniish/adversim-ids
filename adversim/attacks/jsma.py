"""JSMA — Jacobian-based Saliency Map Attack."""

import numpy as np
from art.attacks.evasion import SaliencyMapMethod

from adversim.attacks.base import BaseAttack
from adversim.models.mlp import MLPIDS
from adversim.gym_env.constraints import FeatureConstraints


class JSMAAttack(BaseAttack):
    """White-box saliency-based attack using JSMA via IBM ART.

    Modifies features one at a time based on their saliency score.
    Produces sparse perturbations — fewer features changed.
    """

    def __init__(
        self,
        ids_model: MLPIDS,
        constraints: FeatureConstraints,
        theta: float = 0.1,
        gamma: float = 1.0,
    ):
        super().__init__(ids_model, constraints)
        self.theta = theta
        self.gamma = gamma

        art_classifier = ids_model.get_art_classifier()
        self.attack = SaliencyMapMethod(
            classifier=art_classifier,
            theta=theta,
            gamma=gamma,
        )

    def generate(self, X: np.ndarray) -> np.ndarray:
        X_adv = self.attack.generate(x=X.astype(np.float32))
        delta = X_adv - X
        X_adv = self.constraints.apply(X, delta)
        return X_adv.astype(np.float32)

    @property
    def name(self) -> str:
        return "jsma"
