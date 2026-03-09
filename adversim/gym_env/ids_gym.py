"""IDSGym — Gymnasium environment for adversarial IDS evasion."""

import gymnasium
import numpy as np
from gymnasium import spaces

from adversim.models.base import IDSModel
from adversim.data.base import BaseDataset
from adversim.gym_env.constraints import FeatureConstraints


class IDSGym(gymnasium.Env):
    """OpenAI Gym environment where an attacker perturbs network traffic
    features to evade an ML-based intrusion detection system.

    Observation: Normalized feature vector of a network flow.
    Action: Delta perturbation on mutable features only.
    Reward: +1.0 if IDS is fooled, -0.01 per step, -1.0 if detected at max_steps.
    Termination: IDS classifies perturbed flow as benign OR max_steps reached.

    Supports two action modes:
      - continuous (default): Box action space for PPO/SAC — each action is
        a float perturbation per mutable feature simultaneously.
      - discrete: Discrete action space for DQN — agent picks ONE feature-
        magnitude pair per step. Action = feature_idx * n_bins + bin_idx,
        giving Discrete(n_mutable * n_bins) total actions.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        ids_model: IDSModel,
        dataset: BaseDataset,
        max_steps: int = 100,
        perturbation_budget: float = 0.1,
        reward_on_success: float = 1.0,
        step_penalty: float = -0.01,
        discrete: bool = False,
        n_bins: int = 5,
    ):
        super().__init__()

        self.ids_model = ids_model
        self.dataset = dataset
        self.max_steps = max_steps
        self.perturbation_budget = perturbation_budget
        self.reward_on_success = reward_on_success
        self.step_penalty = step_penalty
        self.discrete = discrete
        self.n_bins = n_bins

        self.constraints = FeatureConstraints(
            mask=dataset.feature_mask,
            x_min=0.0,
            x_max=1.0,
        )

        n_features = dataset.n_features
        n_mutable = self.constraints.n_mutable

        # Observation: full feature vector
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(n_features,), dtype=np.float32
        )

        if discrete:
            # Agent picks ONE (feature, magnitude) pair per step.
            # Action i → feature_idx = i // n_bins, bin_idx = i % n_bins
            # e.g. n_mutable=16, n_bins=5 → Discrete(80)
            self.action_space = spaces.Discrete(n_mutable * n_bins)
            self._bin_values = np.linspace(
                -perturbation_budget, perturbation_budget, n_bins
            )
        else:
            # Continuous action for PPO/SAC — all features at once
            self.action_space = spaces.Box(
                low=-perturbation_budget,
                high=perturbation_budget,
                shape=(n_mutable,),
                dtype=np.float32,
            )

        # Internal state
        self._attack_samples = self._get_attack_samples()
        self._current_obs: np.ndarray | None = None
        self._original_obs: np.ndarray | None = None
        self._step_count = 0

    def _get_attack_samples(self) -> np.ndarray:
        """Get all attack-labeled samples from the test set."""
        mask = self.dataset.y_test == 1
        attack_samples = self.dataset.X_test[mask]
        if len(attack_samples) == 0:
            raise ValueError("No attack samples found in test set.")
        return attack_samples

    def _decode_discrete_action(self, action: int) -> np.ndarray:
        """Map a single discrete action to a perturbation delta vector.

        Action = feature_idx * n_bins + bin_idx
        Returns compact action array (n_mutable,) with all zeros except
        the selected feature set to the selected bin magnitude.
        """
        n_mutable = self.constraints.n_mutable
        feature_idx = action // self.n_bins
        bin_idx = action % self.n_bins

        compact_action = np.zeros(n_mutable, dtype=np.float32)
        compact_action[feature_idx] = self._bin_values[bin_idx]
        return compact_action

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Sample a random attack flow
        idx = self.np_random.integers(0, len(self._attack_samples))
        self._original_obs = self._attack_samples[idx].copy()
        self._current_obs = self._original_obs.copy()
        self._step_count = 0

        info = {
            "original_prediction": int(
                self.ids_model.predict(self._original_obs.reshape(1, -1))[0]
            ),
        }
        return self._current_obs.copy(), info

    def step(self, action):
        self._step_count += 1

        # Convert discrete action to compact continuous perturbation
        if self.discrete:
            compact_action = self._decode_discrete_action(int(action))
        else:
            compact_action = action

        # Expand compact action to full feature space
        delta = self.constraints.expand_action(compact_action, self.dataset.n_features)

        # Apply constraint mask and clip
        self._current_obs = self.constraints.apply(self._current_obs, delta)

        # Query IDS
        prediction = self.ids_model.predict(self._current_obs.reshape(1, -1))[0]
        confidence = float(
            self.ids_model.predict_proba(self._current_obs.reshape(1, -1))[0]
        )

        # Determine reward and termination
        evaded = prediction == 0  # IDS thinks it's benign
        truncated = self._step_count >= self.max_steps
        terminated = evaded

        if evaded:
            reward = self.reward_on_success
        elif truncated:
            reward = -1.0
        else:
            reward = self.step_penalty

        info = {
            "prediction": int(prediction),
            "confidence": confidence,
            "step": self._step_count,
            "evaded": bool(evaded),
            "l2_distance": float(
                np.linalg.norm(self._current_obs - self._original_obs)
            ),
        }

        return self._current_obs.copy(), reward, terminated, truncated, info
