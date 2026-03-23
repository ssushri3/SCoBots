"""
test_parser.py

Run with:
    /nethome/ssushri3/miniconda3/envs/craftax/bin/python scobi/craftax/test_parser.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import jax
import numpy as np

from craftax.craftax_classic.envs.craftax_symbolic_env import (
    CraftaxClassicSymbolicEnv,
    get_map_obs_shape,
    get_inventory_obs_shape,
)
from scobi.craftax.craftax_parser import CraftaxParser

env    = CraftaxClassicSymbolicEnv()
parser = CraftaxParser(get_map_obs_shape(), get_inventory_obs_shape())

key        = jax.random.PRNGKey(0)
key, sub   = jax.random.split(key)
obs, state = env.reset(sub)

# ------------------------------------------------------------------
# 1. Confirm state.player_position before anything else
# ------------------------------------------------------------------
print("--- state.player_position ---")
print("  value :", state.player_position)
print("  type  :", type(state.player_position))
print("  shape :", getattr(state.player_position, 'shape', 'no shape attr'))
print("  dtype :", getattr(state.player_position, 'dtype', 'no dtype attr'))

# ------------------------------------------------------------------
# 2. Parse and check top-level keys
# ------------------------------------------------------------------
parsed = parser.parse(obs, state)

assert "player_pos"   in parsed, "missing player_pos"
assert "objects"      in parsed, "missing objects"
assert "inventory"    in parsed, "missing inventory"
assert "player_stats" in parsed, "missing player_stats"
assert "mobs"         in parsed, "missing mobs"
assert "arrows"       in parsed, "missing arrows"
print("\nKeys present: OK")

# ------------------------------------------------------------------
# 3. Player pos is map center
# ------------------------------------------------------------------
h, w, _ = get_map_obs_shape()
assert parsed["player_pos"] == (h // 2, w // 2), (
    f"Expected ({h//2}, {w//2}), got {parsed['player_pos']}"
)
print(f"Player pos = {parsed['player_pos']}  (map center {h}x{w}): OK")

# ------------------------------------------------------------------
# 4. Inventory fields
# ------------------------------------------------------------------
inv = parsed["inventory"]
for field in ["wood", "stone", "coal", "iron",
              "wood_pickaxe", "stone_pickaxe", "iron_sword"]:
    assert field in inv, f"Missing inventory field: {field}"
    assert isinstance(inv[field], float), f"{field} is not float: {type(inv[field])}"
print(f"Inventory fields present and typed: OK")
print(f"  Sample values: wood={inv['wood']}, stone={inv['stone']}, iron={inv['iron']}")

# ------------------------------------------------------------------
# 5. Player stats
# ------------------------------------------------------------------
stats = parsed["player_stats"]
for field in ["health", "food", "drink", "energy", "is_sleeping", "light_level"]:
    assert field in stats, f"Missing stat: {field}"
    assert isinstance(stats[field], float), f"{field} not float: {type(stats[field])}"

print(f"\nPlayer stats: OK")
for k, v in stats.items():
    print(f"  {k:<15} = {v:.3f}")

# ------------------------------------------------------------------
# 6. Mob structure
# ------------------------------------------------------------------
for mob_name in ["zombies", "cows", "skeletons"]:
    mob = parsed["mobs"][mob_name]
    for key_ in ["positions", "health", "masks", "cooldowns"]:
        assert key_ in mob, f"{mob_name} missing {key_}"
    n = len(mob["masks"])
    assert len(mob["positions"]) == n, f"{mob_name} positions length mismatch"
    assert len(mob["health"])    == n, f"{mob_name} health length mismatch"
    assert len(mob["cooldowns"]) == n, f"{mob_name} cooldowns length mismatch"
    alive = sum(mob["masks"])
    print(f"  {mob_name:<12}: {n} total, {alive} alive")
print("Mob structure: OK")

# ------------------------------------------------------------------
# 7. Mob positions are in local coordinates (sanity range check)
# ------------------------------------------------------------------
pp = parsed["player_pos"]
for mob_name in ["zombies", "cows", "skeletons"]:
    for alive, pos in zip(
        parsed["mobs"][mob_name]["masks"],
        parsed["mobs"][mob_name]["positions"]
    ):
        if alive:
            dist = abs(pos[0] - pp[0]) + abs(pos[1] - pp[1])
            assert dist <= 25, (
                f"{mob_name} local pos {pos} seems wrong "
                f"(manhattan dist={dist} from center {pp})"
            )
print("Mob local coordinates in range: OK")

# ------------------------------------------------------------------
# 8. Arrows
# ------------------------------------------------------------------
arrows = parsed["arrows"]
for key_ in ["positions", "directions", "masks"]:
    assert key_ in arrows, f"Arrows missing {key_}"
n_arrows = len(arrows["masks"])
active   = sum(arrows["masks"])
print(f"\nArrows: {n_arrows} total, {active} active: OK")

# ------------------------------------------------------------------
# 9. Block objects
# ------------------------------------------------------------------
objects = parsed["objects"]
for expected in ["TREE", "WATER", "STONE", "GRASS"]:
    assert expected in objects, f"Missing block type: {expected}"
print(f"\nBlock objects present: OK")
print(f"  TREE={len(objects.get('TREE',[]))}, "
      f"WATER={len(objects.get('WATER',[]))}, "
      f"STONE={len(objects.get('STONE',[]))}, "
      f"GRASS={len(objects.get('GRASS',[]))}")

# ------------------------------------------------------------------
# 10. Survive 20 steps, confirm no crash and stats change
# ------------------------------------------------------------------
health_vals = [stats["health"]]
food_vals   = [stats["food"]]

for step in range(20):
    key, sub  = jax.random.split(key)
    action    = int(env.action_space(env.default_params).sample(sub))
    key, sub  = jax.random.split(key)
    obs, state, reward, done, _ = env.step(sub, state, action)
    parsed    = parser.parse(obs, state)
    health_vals.append(parsed["player_stats"]["health"])
    food_vals.append(parsed["player_stats"]["food"])
    if done:
        key, sub   = jax.random.split(key)
        obs, state = env.reset(sub)
        print(f"  Episode ended at step {step}, reset OK")

print(f"\n20-step rollout: OK")
print(f"  health range: {min(health_vals):.1f} - {max(health_vals):.1f}")
print(f"  food range:   {min(food_vals):.1f} - {max(food_vals):.1f}")

# Check stats are not frozen (at least one should vary over 20 steps
# unless agent is extremely lucky - acceptable flakiness)
all_same_health = len(set(health_vals)) == 1
all_same_food   = len(set(food_vals))   == 1
if all_same_health and all_same_food:
    print("  [WARN] health and food both constant over 20 steps - "
          "may be fine for very short runs, extend to 100 steps if concerned")
else:
    print("  Stats vary across steps: OK")

print("\nAll parser tests passed.")
