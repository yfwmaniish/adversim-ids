from adversim.data.nslkdd import NSLKDDDataset
from adversim.gym_env.ids_gym import IDSGym
from adversim.models.random_forest import RandomForestIDS
from adversim.gym_env.constraints import FeatureConstraints

ds = NSLKDDDataset()
ds.load_and_preprocess()
rf = RandomForestIDS()
rf.load("models/saved/rf_nslkdd.pkl")

# Test 1: Discrete env for DQN
print("=== Test 1: Discrete IDSGym (for DQN) ===")
env = IDSGym(ids_model=rf, dataset=ds, discrete=True, n_bins=5)
obs, info = env.reset()
print(f"Action space: {env.action_space}")
action = env.action_space.sample()
print(f"Sample action: {action}")
obs, reward, term, trunc, info = env.step(action)
print(f"Step OK - reward={reward:.3f}, pred={info['prediction']}")
print("PASS\n")

# Test 2: Continuous env for PPO
print("=== Test 2: Continuous IDSGym (for PPO) ===")
env2 = IDSGym(ids_model=rf, dataset=ds, discrete=False)
print(f"Action space: {env2.action_space}")
obs2, _ = env2.reset()
action2 = env2.action_space.sample()
obs2, r2, _, _, _ = env2.step(action2)
print("PASS\n")

# Test 3: RF get_art_classifier with ZOO
print("=== Test 3: RF ART wrapper for ZOO ===")
art_clf = rf.get_art_classifier()
print(f"ART classifier type: {type(art_clf).__name__}")
from adversim.attacks.zoo import ZOOAttack
constraints = FeatureConstraints(mask=ds.feature_mask)
zoo = ZOOAttack(rf, constraints, max_iter=5)
print(f"ZOO attack created successfully")
import numpy as np
X_test = ds.X_test[ds.y_test == 1][:3]
X_adv = zoo.generate(X_test)
print(f"Generated {X_adv.shape} adversarial samples")
print("PASS\n")

# Test 4: DQN trains without crashing
print("=== Test 4: DQN training (500 steps) ===")
from adversim.attacks.rl_agent import RLAttack
dqn = RLAttack(rf, constraints, ds, algorithm="dqn", total_timesteps=500)
dqn.train()
print("DQN trained successfully")
X_adv_dqn = dqn.generate(X_test[:2])
print(f"DQN generated {X_adv_dqn.shape} adversarial samples")
print("PASS\n")

print("ALL SMOKE TESTS PASSED")
