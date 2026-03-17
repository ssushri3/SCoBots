import jax

from craftax.craftax_classic.envs.craftax_symbolic_env import (
    CraftaxClassicSymbolicEnv,
    get_map_obs_shape,
    get_inventory_obs_shape
)

from scobi.craftax.craftax_parser import CraftaxParser
from scobi.craftax.features import build_feature_vector


env = CraftaxClassicSymbolicEnv()

key = jax.random.PRNGKey(0)

obs, state = env.reset(key)

map_shape = get_map_obs_shape()
inventory_size = get_inventory_obs_shape()

parser = CraftaxParser(map_shape, inventory_size)

parsed = parser.parse(obs)

features = build_feature_vector(parsed)

print("feature vector:", features)
print("feature dimension:", len(features))