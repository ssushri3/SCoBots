import jax
import numpy as np
import gymnasium as gym

from craftax.craftax_classic.envs.craftax_symbolic_env import CraftaxClassicSymbolicEnv


class RawSymbolicEnv(gym.Env):

    def __init__(self):
        super().__init__()

        self.env = CraftaxClassicSymbolicEnv()
        self.key = jax.random.PRNGKey(0)

        # initialize once to define spaces
        self.key, subkey = jax.random.split(self.key)
        obs, self.state = self.env.reset(subkey)

        flat_obs = np.asarray(obs, dtype=np.float32).reshape(-1)

        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(flat_obs.shape[0],),
            dtype=np.float32
        )

        self.action_space = gym.spaces.Discrete(self.env.num_actions)


    def reset(self, seed=None, options=None):

        self.key, subkey = jax.random.split(self.key)
        obs, self.state = self.env.reset(subkey)

        flat_obs = np.asarray(obs, dtype=np.float32).reshape(-1)

        return flat_obs, {}


    def step(self, action):

        self.key, subkey = jax.random.split(self.key)

        obs, self.state, reward, done, info = self.env.step(
            subkey,
            self.state,
            action
        )

        flat_obs = np.asarray(obs, dtype=np.float32).reshape(-1)

        terminated = done
        truncated = False

        return flat_obs, reward, terminated, truncated, info
