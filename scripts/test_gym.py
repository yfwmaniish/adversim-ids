"""Test the IDSGym environment with gymnasium env_checker."""
from adversim.data.nslkdd import NSLKDDDataset
from adversim.models.random_forest import RandomForestIDS
from adversim.gym_env.ids_gym import IDSGym
from gymnasium.utils.env_checker import check_env

# Load
ds = NSLKDDDataset()
ds.load_and_preprocess()

rf = RandomForestIDS()
rf.load("models/saved/rf_nslkdd.pkl")

# Create env
env = IDSGym(ids_model=rf, dataset=ds)
print(f"Observation space: {env.observation_space}")
print(f"Action space: {env.action_space}")

# Run env checker
print("\nRunning gymnasium env_checker...")
try:
    check_env(env.unwrapped, skip_render_check=True)
    print("check_env PASSED!")
except Exception as e:
    print(f"check_env FAILED: {e}")

# Manual test: run one episode
print("\nRunning manual episode...")
obs, info = env.reset()
print(f"Reset — obs shape: {obs.shape}, original pred: {info['original_prediction']}")

total_reward = 0
for step in range(20):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    if terminated or truncated:
        print(f"  Episode ended at step {step+1}: evaded={info['evaded']}, reward={total_reward:.2f}")
        break

if not (terminated or truncated):
    print(f"  Episode still running after 20 steps. Total reward: {total_reward:.2f}")

print("\nGym environment test complete!")
