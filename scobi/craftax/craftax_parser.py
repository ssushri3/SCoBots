"""
craftax_parser.py

Parses Craftax-Classic (obs, state) pairs into structured concept inputs.

Design:
    Map + inventory  — from flat obs  (reliable, documented layout)
    Stats + mobs + arrows — from EnvState directly (no offset arithmetic)

Usage:
    parsed = parser.parse(obs, state)
"""

import numpy as np

INVENTORY_FIELDS = [
    "wood", "stone", "coal", "iron", "diamond", "sapling",
    "wood_pickaxe", "stone_pickaxe", "iron_pickaxe",
    "wood_sword",   "stone_sword",   "iron_sword",
]


class CraftaxParser:

    def __init__(self, map_shape, inventory_size):
        self.map_h, self.map_w, self.map_c = map_shape
        self.map_flat       = self.map_h * self.map_w * self.map_c
        self.inventory_size = inventory_size
        # Player is always at center of local symbolic view (Craftax design)
        self.player_pos = (self.map_h // 2, self.map_w // 2)

    def parse(self, obs, state):
        obs = np.asarray(obs, dtype=np.float32)
        map_grid  = self._parse_map(obs)
        inventory = self._parse_inventory(obs)
        objects   = self._extract_block_objects(map_grid)
        return {
            "player_pos":   self.player_pos,
            "objects":      objects,
            "inventory":    inventory,
            "player_stats": self._parse_player_stats(state),
            "mobs":         self._parse_mobs(state),
            "arrows":       self._parse_arrows(state),
        }

    # ------------------------------------------------------------------

    def _parse_map(self, obs):
        return obs[:self.map_flat].reshape(self.map_h, self.map_w, self.map_c)

    def _parse_inventory(self, obs):
        raw = obs[self.map_flat : self.map_flat + self.inventory_size]
        return {f: float(raw[i]) for i, f in enumerate(INVENTORY_FIELDS)
                if i < len(raw)}

    def _extract_block_objects(self, map_grid):
        try:
            from craftax.craftax_classic.envs.craftax_symbolic_env import BlockType
        except ImportError:
            from craftax.craftax_classic.constants import BlockType
        objects = {}
        for block in BlockType:
            ch = block.value
            if ch >= self.map_c:
                continue
            coords = np.argwhere(map_grid[:, :, ch] > 0.5)
            objects[block.name] = [tuple(c) for c in coords]
        return objects

    def _parse_player_stats(self, state):
        return {
            "health":      float(state.player_health),
            "food":        float(state.player_food),
            "drink":       float(state.player_drink),
            "energy":      float(state.player_energy),
            "is_sleeping": float(state.is_sleeping),
            "light_level": float(state.light_level),
        }

    def _parse_mobs(self, state):
        gp = np.asarray(state.player_position, dtype=np.int32)
        return {
            "zombies":   self._mob_to_local(state.zombies,   gp),
            "cows":      self._mob_to_local(state.cows,      gp),
            "skeletons": self._mob_to_local(state.skeletons, gp),
        }

    def _mob_to_local(self, mob, global_player):
        lc       = np.array(self.player_pos, dtype=np.int32)
        pos_arr  = np.asarray(mob.position,        dtype=np.int32)
        hp_arr   = np.asarray(mob.health,          dtype=np.float32)
        mask_arr = np.asarray(mob.mask,            dtype=bool)
        cd_arr   = np.asarray(mob.attack_cooldown, dtype=np.float32)

        positions, health, masks, cooldowns = [], [], [], []
        for i in range(len(mask_arr)):
            local = (pos_arr[i] - global_player) + lc
            row, col = int(local[0]), int(local[1])
            in_view  = (0 <= row < self.map_h) and (0 <= col < self.map_w)
            positions.append((row, col))
            health.append(float(hp_arr[i]))
            masks.append(bool(mask_arr[i]) and in_view)
            cooldowns.append(float(cd_arr[i]))

        return {"positions": positions, "health": health,
                "masks": masks, "cooldowns": cooldowns}

    def _parse_arrows(self, state):
        gp      = np.asarray(state.player_position, dtype=np.int32)
        lc      = np.array(self.player_pos, dtype=np.int32)
        pos_arr = np.asarray(state.arrows.position, dtype=np.int32)
        msk_arr = np.asarray(state.arrows.mask,     dtype=bool)
        dir_arr = np.asarray(state.arrow_directions, dtype=np.float32)

        positions, directions, masks = [], [], []
        for i in range(len(msk_arr)):
            local    = (pos_arr[i] - gp) + lc
            row, col = int(local[0]), int(local[1])
            in_view  = (0 <= row < self.map_h) and (0 <= col < self.map_w)
            positions.append((row, col))
            directions.append(tuple(float(x) for x in dir_arr[i]))
            masks.append(bool(msk_arr[i]) and in_view)

        return {"positions": positions, "directions": directions, "masks": masks}