CONCEPT_CONFIGS = {

    "scobots_pruned": {
        "objects": ["TREE", "WATER", "STONE"],
        "topk": 1,
        "include_inventory": False,
    },

    "scobots_full": {
        "objects": ["TREE", "WATER", "STONE", "COAL", "IRON", "DIAMOND"],
        "topk": 1,
        "include_inventory": True,
    },

    "medium": {
        "objects": [
            "TREE","WATER","STONE","COAL","IRON","DIAMOND",
            "PLANT","RIPE_PLANT","LAVA","SAND"
        ],
        "topk": 2,
        "include_inventory": True,
    },

    "large": {
        "objects": [
            "TREE","WATER","STONE","COAL","IRON","DIAMOND",
            "PLANT","RIPE_PLANT","LAVA","SAND","PATH","GRASS"
        ],
        "topk": 3,
        "include_inventory": True,
    },

}
FEATURE_CONFIGS = CONCEPT_CONFIGS