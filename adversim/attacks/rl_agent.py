"""RL-based adversarial attacks using PPO and DQN via Stable-Baselines3."""

import numpy as np
from pathlib import Path
from stable_baselines3 import PPO, DQN

from adversim.attacks.base import BaseAttack
from adversim.models.base import IDSModel
from adversim.data.base import BaseDataset
from adversim.gym_env.ids_gym import IDSGym
from adversim.gym_env.constraints import FeatureConstraints


class RLAttack(BaseAttack):
    """RL agent (PPO or DQN) trained to evade an IDS.

    PPO uses continuous action space (Box).
    DQN uses discrete action space (MultiDiscrete with n_bins per feature).

    Trains an RL agent on the IDSGym environment, then uses it to
    generate adversarial examples by running episodes.
    """

    def __init__(
        self,
        ids_model: IDSModel,
        constraints: FeatureConstraints,
        dataset: BaseDataset,
        algorithm: str = "ppo",
        total_timesteps: int = 100_000,
        n_bins: int = 5,
        model_path: str | Path | None = None,
    ):
        super().__init__(ids_model, constraints)
        self.dataset = dataset
        self.algorithm = algorithm.lower()
        self.total_timesteps = total_timesteps
        self.n_bins = n_bins

        # DQN needs discrete action space, PPO uses continuous
        use_discrete = self.algorithm == "dqn"
        self.env = IDSGym(
            ids_model=ids_model,
            dataset=dataset,
            discrete=use_discrete,
            n_bins=n_bins,
        )

        if model_path and Path(model_path).exists():
            self._load_agent(model_path)
        else:
            self.agent = None

    def train(self, total_timesteps: int | None = None, seed: int | None = None) -> None:
        """Train the RL agent on the IDSGym environment.

        Args:
            total_timesteps: Override the configured training budget.
            seed: RNG seed for the SB3 agent (and its env). Pass distinct
                seeds to obtain genuine, reproducible training variance for
                multi-seed mean +/- SD reporting.
        """
        timesteps = total_timesteps or self.total_timesteps

        if self.algorithm == "ppo":
            self.agent = PPO(
                "MlpPolicy", self.env,
                n_steps=2048, batch_size=64, n_epochs=10,
                seed=seed,
                verbose=1,
            )
        elif self.algorithm == "dqn":
            self.agent = DQN(
                "MlpPolicy", self.env,
                buffer_size=10000, exploration_fraction=0.3,
                learning_starts=1000,
                seed=seed,
                verbose=1,
            )
        else:
            raise ValueError(f"Unknown RL algorithm: {self.algorithm}")

        self.agent.learn(total_timesteps=timesteps)

    def generate(self, X: np.ndarray) -> np.ndarray:
        """Generate adversarial examples by running the trained RL agent.

        For each sample in X, reset the env with that sample and run
        the agent until evasion or max_steps.
        """
        if self.agent is None:
            raise RuntimeError("Call train() first or load a saved agent.")

        X_adv = np.zeros_like(X)

        for i in range(len(X)):
            obs, _ = self.env.reset()
            # Override the env's sampled observation with our target
            self.env._current_obs = X[i].copy()
            self.env._original_obs = X[i].copy()
            obs = X[i].copy()

            done = False
            while not done:
                action, _ = self.agent.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated

            X_adv[i] = obs

        return X_adv.astype(np.float32)

    def save_agent(self, path: str | Path) -> None:
        if self.agent is None:
            raise RuntimeError("No agent to save. Call train() first.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.agent.save(str(path))

    def _load_agent(self, path: str | Path) -> None:
        cls = PPO if self.algorithm == "ppo" else DQN
        self.agent = cls.load(str(path), env=self.env)

    @property
    def name(self) -> str:
        return f"rl_{self.algorithm}"
