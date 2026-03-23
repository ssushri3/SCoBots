"""
test_feature_env.py

Run with:
    /nethome/ssushri3/miniconda3/envs/craftax/bin/python scobi/craftax/test_feature_env.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
from scobi.craftax.feature_env import CraftaxFeatureEnv

CONFIGS = ["scobots_pruned", "scobots_full", "medium", "large"]

# ------------------------------------------------------------------
# 1. Per-config: spaces, shapes, dtypes
# ------------------------------------------------------------------
print("--- Per-config space and shape checks ---\n")

for config in CONFIGS:
    env = CraftaxFeatureEnv(feature_config=config, seed=42)

    # reset
    obs, info = env.reset()
    assert isinstance(obs, np.ndarray),       f"{config}: obs is not ndarray"
    assert obs.dtype == np.float32,           f"{config}: obs dtype is {obs.dtype}"
    assert obs.shape == (env.n_concepts,),    f"{config}: obs shape {obs.shape} != ({env.n_concepts},)"
    assert len(env.concept_labels) == env.n_concepts, (
        f"{config}: {len(env.concept_labels)} labels vs {env.n_concepts} n_concepts"
    )

    # step
    action = env.action_space.sample()
    obs2, reward, terminated, truncated, info = env.step(action)
    assert obs2.shape == (env.n_concepts,),   f"{config}: step obs shape wrong"
    assert isinstance(reward,     float),     f"{config}: reward not float"
    assert isinstance(terminated, bool),      f"{config}: terminated not bool"
    assert isinstance(truncated,  bool),      f"{config}: truncated not bool"
    assert truncated == False,                f"{config}: truncated should always be False"

    print(f"  {config:<20} dim={env.n_concepts:4d}  "
          f"obs_ok  step_ok  labels={len(env.concept_labels)}")

print("\nAll space/shape checks: OK")

# ------------------------------------------------------------------
# 2. Perturbation: single concept
# ------------------------------------------------------------------
print("\n--- Single-concept perturbation ---\n")

env  = CraftaxFeatureEnv(feature_config="scobots_full", seed=0)
obs, _ = env.reset()

# perturb first concept
perturbed = env.perturb(obs, 0, 99.0)
assert perturbed[0] == 99.0,                          "perturb: index 0 not set"
assert np.array_equal(perturbed[1:], obs[1:]),        "perturb: other indices changed"
assert not np.array_equal(perturbed, obs) or obs[0] == 99.0, "perturb: no change"
print("  Single-concept perturb: OK")

# perturb last concept
last = env.n_concepts - 1
perturbed = env.perturb(obs, last, -5.0)
assert perturbed[last] == -5.0,                       "perturb: last index not set"
assert np.array_equal(perturbed[:last], obs[:last]),  "perturb: earlier indices changed"
print("  Last-index perturb: OK")

# perturb does not modify original
original_copy = obs.copy()
_ = env.perturb(obs, 0, 99.0)
assert np.array_equal(obs, original_copy),            "perturb: modified original array"
print("  Original array not modified: OK")

# ------------------------------------------------------------------
# 3. Perturbation: group
# ------------------------------------------------------------------
print("\n--- Group perturbation ---\n")

for group in ["zombie", "survival", "precond", "player"]:
    indices = [i for i, l in enumerate(env.concept_labels) if group in l]
    if not indices:
        print(f"  [SKIP] group '{group}' not present in scobots_full")
        continue
    perturbed = env.perturb_group(obs, group, value=0.0)
    for i in indices:
        assert perturbed[i] == 0.0, f"perturb_group '{group}': index {i} not zeroed"
    non_group = [i for i in range(env.n_concepts) if i not in indices]
    assert np.array_equal(perturbed[non_group], obs[non_group]), (
        f"perturb_group '{group}': non-group indices changed"
    )
    print(f"  group '{group:<12}': {len(indices)} concepts zeroed: OK")

# ------------------------------------------------------------------
# 4. concept_index
# ------------------------------------------------------------------
print("\n--- concept_index ---\n")

for name in ["player.health", "player.food", "player.drink", "player.energy"]:
    try:
        idx = env.concept_index(name)
        assert isinstance(idx, int)
        assert env.concept_labels[idx] == name, (
            f"concept_index('{name}') returned {idx} "
            f"but label is '{env.concept_labels[idx]}'"
        )
        print(f"  concept_index('{name}') = {idx}: OK")
    except KeyError as e:
        print(f"  [WARN] {e}")

# ambiguous name should raise
try:
    env.concept_index("dist")   # will match many labels
    print("  [WARN] ambiguous name did not raise KeyError")
except KeyError as e:
    print(f"  Ambiguous name raises KeyError: OK")

# missing name should raise
try:
    env.concept_index("NONEXISTENT_CONCEPT_XYZ")
    print("  [WARN] missing name did not raise KeyError")
except KeyError:
    print("  Missing name raises KeyError: OK")

# ------------------------------------------------------------------
# 5. Seed reproducibility
# ------------------------------------------------------------------
print("\n--- Seed reproducibility ---\n")

env_a = CraftaxFeatureEnv(feature_config="scobots_pruned", seed=7)
env_b = CraftaxFeatureEnv(feature_config="scobots_pruned", seed=7)

obs_a, _ = env_a.reset()
obs_b, _ = env_b.reset()
assert np.array_equal(obs_a, obs_b), "Same seed produces different reset obs"
print("  Same seed -> same reset obs: OK")

obs_a2, _, _, _, _ = env_a.step(0)
obs_b2, _, _, _, _ = env_b.step(0)
assert np.array_equal(obs_a2, obs_b2), "Same seed + same action -> different step obs"
print("  Same seed + same action -> same step obs: OK")

env_c = CraftaxFeatureEnv(feature_config="scobots_pruned", seed=99)
obs_c, _ = env_c.reset()
assert not np.array_equal(obs_a, obs_c), (
    "Different seeds produce identical reset obs - unexpected"
)
print("  Different seeds -> different reset obs: OK")

# ------------------------------------------------------------------
# 6. Full episode rollout - no crash, reward accumulates
# ------------------------------------------------------------------
print("\n--- Full episode rollout ---\n")

env     = CraftaxFeatureEnv(feature_config="scobots_full", seed=0)
obs, _  = env.reset()
total_r = 0.0
steps   = 0
max_steps = 1000

while steps < max_steps:
    obs, r, done, _, _ = env.step(env.action_space.sample())
    total_r += r
    steps   += 1
    if done:
        break

print(f"  Steps: {steps}  Total reward: {total_r:.3f}  Done: {done}")
assert not np.any(np.isnan(obs)), "NaN in obs after rollout"
print("  No NaN in final obs: OK")

# ------------------------------------------------------------------
# 7. print_concepts smoke test
# ------------------------------------------------------------------
print("\n--- print_concepts smoke test ---\n")
env = CraftaxFeatureEnv(feature_config="scobots_pruned", seed=0)
obs, _ = env.reset()
print("  Labels only:")
env.print_concepts()
print("\n  Labels + values:")
env.print_concepts(obs)

print("\nAll feature_env tests passed.")
