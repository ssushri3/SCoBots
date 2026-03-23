"""
feature_env.py

Gymnasium wrapper around Craftax-Classic that produces a SCoBots-style
concept bottleneck observation vector Φ.
"""

import jax
import numpy as np
import gymnasium as gym

from craftax.craftax_classic.envs.craftax_symbolic_env import (
    CraftaxClassicSymbolicEnv,
    get_map_obs_shape,
    get_inventory_obs_shape,
)

from scobi.craftax.craftax_parser import CraftaxParser
from scobi.craftax.features import (
    build_feature_vector,
    build_feature_vector_with_labels,
)


class CraftaxFeatureEnv(gym.Env):
    """
    Craftax-Classic with a concept bottleneck observation space.

    Parameters
    ----------
    feature_config : str
        'scobots_pruned' | 'scobots_full' | 'medium' | 'large' | 'exhaustive'
    seed : int
    """

    metadata = {"render_modes": []}

    def __init__(self, feature_config="scobots_pruned", seed=0):
        super().__init__()

        self.env = CraftaxClassicSymbolicEnv()
        self.feature_config = feature_config

        self.parser = CraftaxParser(
            map_shape      = get_map_obs_shape(),
            inventory_size = get_inventory_obs_shape(),
        )

        self.key = jax.random.PRNGKey(seed)

        # Warm-start: one reset to determine obs shape and labels
        self.key, subkey = jax.random.split(self.key)
        init_obs, self.state = self.env.reset(subkey)

        feats, labels = build_feature_vector_with_labels(
            self.parser.parse(init_obs, self.state),
            self.feature_config,
        )
        feats = np.asarray(feats, dtype=np.float32)

        self.concept_labels = labels
        self.n_concepts     = len(feats)

        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.n_concepts,),
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Discrete(self.env.num_actions)

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.key = jax.random.PRNGKey(seed)
        self.key, subkey = jax.random.split(self.key)
        obs, self.state = self.env.reset(subkey)
        return self._to_features(obs), {}

    def step(self, action):
        self.key, subkey = jax.random.split(self.key)
        obs, self.state, reward, done, info = self.env.step(
            subkey, self.state, int(action)
        )
        return self._to_features(obs), float(reward), bool(done), False, info

    # ------------------------------------------------------------------
    # Causal perturbation interface
    # ------------------------------------------------------------------

    def perturb(self, feature_vector, concept_index, value=0.0):
        """
        Return copy of feature_vector with concept[concept_index] = value.

        Causal influence of concept k:
            CI(k) = E_s [ KL( π(Φ(s)) || π(perturb(Φ(s), k, 0)) ) ]
        """
        out = feature_vector.copy()
        out[concept_index] = value
        return out

    def perturb_group(self, feature_vector, group_name, value=0.0):
        """
        Zero all concepts whose label contains group_name.
        Example group names: 'zombie', 'survival', 'precond', 'res.TREE'
        """
        out = feature_vector.copy()
        for i, label in enumerate(self.concept_labels):
            if group_name in label:
                out[i] = value
        return out

    def concept_index(self, name):
        """Return index by label substring. Raises on ambiguity."""
        matches = [i for i, l in enumerate(self.concept_labels) if name in l]
        if not matches:
            raise KeyError(f"'{name}' not found in {self.concept_labels}")
        if len(matches) > 1:
            raise KeyError(
                f"'{name}' is ambiguous — matches: "
                f"{[self.concept_labels[i] for i in matches]}"
            )
        return matches[0]

    def print_concepts(self, feature_vector=None):
        """Print labels (and optionally values) for debugging / Q2 inspection."""
        if feature_vector is None:
            for i, l in enumerate(self.concept_labels):
                print(f"  [{i:3d}] {l}")
        else:
            for i, (l, v) in enumerate(zip(self.concept_labels, feature_vector)):
                print(f"  [{i:3d}] {l:<50s} = {v:+.4f}")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _to_features(self, obs):
        obs    = np.asarray(obs, dtype=np.float32)
        parsed = self.parser.parse(obs, self.state)
        return np.asarray(
            build_feature_vector(parsed, self.feature_config),
            dtype=np.float32,
        )
