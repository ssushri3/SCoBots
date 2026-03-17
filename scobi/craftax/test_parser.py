import jax
from craftax.craftax_classic.envs.craftax_symbolic_env import (
    CraftaxClassicSymbolicEnv,
    get_map_obs_shape,
    get_inventory_obs_shape
)

from craftax_parser import CraftaxParser


env = CraftaxClassicSymbolicEnv()

key = jax.random.PRNGKey(0)
obs, state = env.reset(key)

map_shape = get_map_obs_shape()
inventory_size = get_inventory_obs_shape()

parser = CraftaxParser(map_shape, inventory_size)

parsed = parser.parse(obs)

print("player position:", parsed["player_pos"])

print("\nDetected objects:\n")

for obj, coords in parsed["objects"].items():
    print(obj, coords)