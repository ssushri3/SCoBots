import jax
import numpy as np
import gymnasium as gym

from craftax.craftax_classic.envs.craftax_symbolic_env import (
    CraftaxClassicSymbolicEnv,
    get_map_obs_shape,
    get_inventory_obs_shape
)

from scobi.craftax.craftax_parser import CraftaxParser
from scobi.craftax.features import build_feature_vector


class CraftaxFeatureEnv(gym.Env):

    def __init__(self, feature_config="scobots_pruned"):
        super().__init__()

        self.env = CraftaxClassicSymbolicEnv()

        map_shape = get_map_obs_shape()
        inventory_size = get_inventory_obs_shape()

        self.parser = CraftaxParser(map_shape, inventory_size)
        self.feature_config = feature_config

        self.key = jax.random.PRNGKey(0)

        # --- DEFINE OBSERVATION SPACE ---
        self.key, subkey = jax.random.split(self.key)
        obs, self.state = self.env.reset(subkey)

        parsed = self.parser.parse(obs)
        sample_features = build_feature_vector(parsed, self.feature_config)
        sample_features = np.asarray(sample_features, dtype=np.float32)

        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(sample_features.shape[0],),
            dtype=np.float32
        )

        # --- ACTION SPACE ---
        self.action_space = gym.spaces.Discrete(self.env.num_actions)


    def reset(self, seed=None, options=None):

        self.key, subkey = jax.random.split(self.key)
        obs, self.state = self.env.reset(subkey)

        parsed = self.parser.parse(obs)
        features = build_feature_vector(parsed, self.feature_config)

        features = np.asarray(features, dtype=np.float32)

        return features, {}


    def step(self, action):

        self.key, subkey = jax.random.split(self.key)

        obs, self.state, reward, done, info = self.env.step(
            subkey,
            self.state,
            action
        )

        parsed = self.parser.parse(obs)
        features = build_feature_vector(parsed, self.feature_config)

        features = np.asarray(features, dtype=np.float32)

        terminated = done
        truncated = False

        return features, reward, terminated, truncated, info