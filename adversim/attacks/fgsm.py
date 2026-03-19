"""FGSM — Fast Gradient Sign Method attack."""

import numpy as np
from art.attacks.evasion import FastGradientMethod

from adversim.attacks.base import BaseAttack
from adversim.models.mlp import MLPIDS
from adversim.gym_env.constraints import FeatureConstraints


class FGSMAttack(BaseAttack):
    """White-box gradient attack using FGSM via IBM ART.

    Requires an MLP model (or any differentiable model wrapped in ART).
    Single-step attack — fastest but least powerful.
    """

    def __init__(
        self,
        ids_model: MLPIDS,
        constraints: FeatureConstraints,
        eps: float = 0.1,
        eps_step: float = 0.01,
        targeted: bool = False,
    ):
        super().__init__(ids_model, constraints)
        self.eps = eps
        self.eps_step = eps_step
        self.targeted = targeted

        art_classifier = ids_model.get_art_classifier()
        self.attack = FastGradientMethod(
            estimator=art_classifier,
            eps=eps,
            eps_step=eps_step,
            targeted=targeted,
        )

    def generate(self, X: np.ndarray) -> np.ndarray:
        X_adv = self.attack.generate(x=X.astype(np.float32))
        # Enforce constraint mask
        delta = X_adv - X
        X_adv = self.constraints.apply(X, delta)
        return X_adv.astype(np.float32)

    @property
    def name(self) -> str:
        return "fgsm"
