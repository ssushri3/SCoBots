class CraftaxParser:
    """
    Converts Craftax symbolic observation into
    SCoBots-style object/property dictionary.
    """

    def __init__(self):
        pass

import numpy as np

OBS_H = 7
OBS_W = 9
BLOCK_TYPES = 13
MOB_TYPES = 4

class CraftaxParser:

    def parse(self, obs):

        # split observation
        map_features = OBS_H * OBS_W * (BLOCK_TYPES + MOB_TYPES)

        grid = obs[:map_features].reshape(
            OBS_H,
            OBS_W,
            BLOCK_TYPES + MOB_TYPES
        )

        block_layer = grid[:, :, :BLOCK_TYPES]
        mob_layer = grid[:, :, BLOCK_TYPES:]

        objects = {
            "trees": [],
            "stone": [],
            "zombies": [],
            "cows": [],
            "skeletons": []
        }

        # example block indices (approximate)
        TREE_ID = 5
        STONE_ID = 3

        for x in range(OBS_H):
            for y in range(OBS_W):

                if block_layer[x, y, TREE_ID] == 1:
                    objects["trees"].append((x, y))

                if block_layer[x, y, STONE_ID] == 1:
                    objects["stone"].append((x, y))

                if mob_layer[x, y, 0] == 1:
                    objects["zombies"].append((x, y))

                if mob_layer[x, y, 1] == 1:
                    objects["cows"].append((x, y))

                if mob_layer[x, y, 2] == 1:
                    objects["skeletons"].append((x, y))

        return objects
