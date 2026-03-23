"""import jax
from craftax.craftax_classic.envs.craftax_symbolic_env import (
    CraftaxClassicSymbolicEnv,
    get_map_obs_shape,
    get_inventory_obs_shape
)

from craftax_parser import CraftaxParser
from relations import nearest_object, direction


env = CraftaxClassicSymbolicEnv()

key = jax.random.PRNGKey(0)

obs, state = env.reset(key)

map_shape = get_map_obs_shape()
inventory_size = get_inventory_obs_shape()

parser = CraftaxParser(map_shape, inventory_size)

parsed = parser.parse(obs)

player = parsed["player_pos"]

trees = parsed["objects"].get("TREE", [])

nearest_tree, dist = nearest_object(player, trees)

print("player:", player)
print("nearest tree:", nearest_tree)
print("distance:", dist)
print("direction:", direction(player, nearest_tree))"""

# test_relations.py
from scobi.craftax.relations import (
    nearest_relation, topk_relation,
    mob_threat_relation, arrow_threat_relation,
    crafting_preconditions, survival_urgency,
)

player = (4, 5)  # center of a 9x11 map

# --- nearest_relation ---
# Object present
vals, labels = nearest_relation(player, [(3, 5)], name="TREE")
assert len(vals) == len(labels) == 7
assert vals[0] == 1.0,          "exists should be 1"
assert vals[1] == 1.0/10.0,     "dist=1, normalized = 0.1"
assert vals[2] == -1.0,         "dy_sign: obj is above player"
assert vals[3] == 0.0,          "dx_sign: same column"
assert vals[4] == -1.0,         "dy_raw"
assert vals[5] == 0.0,          "dx_raw"
assert vals[6] == 1.0,          "adjacent"
print("nearest_relation present: OK")

# Object absent
vals, labels = nearest_relation(player, [], name="TREE")
assert vals[0] == 0.0,  "exists=0 when absent"
assert vals[1] == 1.0,  "dist=1.0 (MAX_DIST normalized) when absent"
assert vals[6] == 0.0,  "not adjacent when absent"
print("nearest_relation absent: OK")

# --- topk_relation ---
positions = [(3,5), (5,5), (4,7)]
vals, labels = topk_relation(player, positions, name="WATER", k=2)
assert len(vals) == len(labels) == 8   # 4 dims * k=2
assert vals[0] == 1.0,   "first slot exists"
assert vals[4] == 1.0,   "second slot exists"
print("topk_relation: OK")

# Absent padding
vals, labels = topk_relation(player, [], name="WATER", k=2)
assert vals[0] == 0.0,   "absent slot exists=0"
assert vals[4] == 0.0,   "absent slot exists=0"
print("topk_relation absent: OK")

# --- mob_threat_relation ---
mob = {
    "positions": [(3,5), (6,6)],
    "health":    [3.0, 5.0],
    "masks":     [True, False],   # only first is alive
    "cooldowns": [0.0, 0.0],
}
vals, labels = mob_threat_relation(player, mob, name="zombie")
assert len(vals) == len(labels) == 8
assert vals[0] == 1.0,   "exists: one alive"
assert vals[4] == 1.0,   "in_melee: dist=1"
print("mob_threat_relation: OK")

# All dead
mob_dead = {"positions":[(3,5)], "health":[3.0], "masks":[False], "cooldowns":[0.0]}
vals, _ = mob_threat_relation(player, mob_dead, name="zombie")
assert vals[0] == 0.0,   "exists=0 when all dead"
print("mob_threat_relation all dead: OK")

# --- arrow_threat_relation ---
arrows = {
    "positions":  [(4, 8)],
    "directions": [( 0, -1)],   # moving left = toward player at (4,5)
    "masks":      [True],
}
vals, labels = arrow_threat_relation(player, arrows)
assert len(vals) == len(labels) == 6
assert vals[0] == 1.0,   "exists"
assert vals[4] == 1.0,   "approaching: arrow moving toward player"
print("arrow_threat_relation approaching: OK")

arrows_away = {
    "positions":  [(4, 8)],
    "directions": [(0, 1)],    # moving right = away from player
    "masks":      [True],
}
vals, _ = arrow_threat_relation(player, arrows_away)
assert vals[4] == 0.0,   "not approaching"
print("arrow_threat_relation not approaching: OK")

# --- crafting_preconditions ---
inv = {"wood": 2.0, "stone": 1.0, "iron": 0.0, "coal": 0.0,
       "wood_pickaxe": 0.0, "stone_pickaxe": 0.0, "iron_pickaxe": 0.0}
vals, labels = crafting_preconditions(inv, near_table=True, near_furnace=False)
assert len(vals) == len(labels) == 9
assert vals[0] == 1.0,   "can craft wood pickaxe"
assert vals[1] == 1.0,   "can craft stone pickaxe"
assert vals[2] == 0.0,   "cannot craft iron pickaxe (no furnace)"
assert vals[6] == 0.0,   "cannot mine stone (no wood pickaxe)"
print("crafting_preconditions: OK")

# --- survival_urgency ---
stats_critical = {"food":0.0, "drink":0.0, "energy":0.0,
                  "health":1.0, "is_sleeping":0.0}
vals, labels = survival_urgency(stats_critical)
assert len(vals) == len(labels) == 8
assert vals[0] == 1.0,   "food_critical"
assert vals[1] == 1.0,   "drink_critical"
assert vals[2] == 1.0,   "energy_critical (not sleeping)"
assert vals[3] == 1.0,   "health_critical"
print("survival_urgency critical: OK")

stats_healthy = {"food":9.0, "drink":9.0, "energy":9.0,
                 "health":9.0, "is_sleeping":0.0}
vals, _ = survival_urgency(stats_healthy)
assert all(v == 0.0 for v in vals), "all zeros when fully healthy"
print("survival_urgency healthy: OK")

print("\nAll relations tests passed.")