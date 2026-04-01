"""ZOO — Zeroth Order Optimization attack."""

import numpy as np
from art.attacks.evasion import ZooAttack as ARTZoo

from adversim.attacks.base import BaseAttack
from adversim.models.base import IDSModel
from adversim.models.mlp import MLPIDS
from adversim.gym_env.constraints import FeatureConstraints


class ZOOAttack(BaseAttack):
    """Black-box query-based attack using ZOO via IBM ART.

    Does not require model gradients — estimates them via finite differences.
    Inherently slow — use small sample sizes for development.
    """

    def __init__(
        self,
        ids_model: MLPIDS,
        constraints: FeatureConstraints,
        confidence: float = 0.5,
        max_iter: int = 50,
        learning_rate: float = 0.01,
        nb_parallel: int = 1,
    ):
        super().__init__(ids_model, constraints)
        self.max_iter = max_iter

        art_classifier = ids_model.get_art_classifier()
        self.attack = ARTZoo(
            classifier=art_classifier,
            confidence=confidence,
            max_iter=max_iter,
            learning_rate=learning_rate,
            nb_parallel=nb_parallel,
            binary_search_steps=5,
        )

    def generate(self, X: np.ndarray) -> np.ndarray:
        X_adv = self.attack.generate(x=X.astype(np.float32))
        delta = X_adv - X
        X_adv = self.constraints.apply(X, delta)
        return X_adv.astype(np.float32)

    @property
    def name(self) -> str:
        return "zoo"
