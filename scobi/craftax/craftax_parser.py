import numpy as np
from craftax.craftax_classic.envs.craftax_symbolic_env import BlockType


class CraftaxParser:

    def __init__(self, map_shape, inventory_size):

        self.map_h, self.map_w, self.map_c = map_shape
        self.map_flat = self.map_h * self.map_w * self.map_c
        self.inventory_size = inventory_size

        self.player_pos = (self.map_h // 2, self.map_w // 2)


    def parse(self, obs):

        map_flat = obs[:self.map_flat]
        inventory = obs[self.map_flat:self.map_flat + self.inventory_size]

        map_grid = map_flat.reshape(
            self.map_h,
            self.map_w,
            self.map_c
        )

        objects = {}

        for block in BlockType:

            channel = block.value

            mask = map_grid[:, :, channel]

            coords = np.argwhere(mask == 1)

            if len(coords) > 0:
                objects[block.name] = coords.tolist()

        return {
            "map": map_grid,
            "inventory": inventory,
            "player_pos": self.player_pos,
            "objects": objects
        }