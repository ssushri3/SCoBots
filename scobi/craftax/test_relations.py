import jax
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
print("direction:", direction(player, nearest_tree))