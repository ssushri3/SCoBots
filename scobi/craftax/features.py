import numpy as np
from scobi.craftax.relations import nearest_object, direction
from scobi.craftax.concept_configs import CONCEPT_CONFIGS


def _count_features(objs):
    return [len(objs)]


def _adjacent_feature(player, objs):
    pos, dist = nearest_object(player, objs)
    if dist is None:
        return [0]
    return [1 if dist == 1 else 0]


def _topk_nearest_features(player, objs, k=2):
    if len(objs) == 0:
        return [10.0, 0.0, 0.0] * k

    dlist = []
    for p in objs:
        p = tuple(p)
        dist = abs(player[0] - p[0]) + abs(player[1] - p[1])
        dy = np.sign(p[0] - player[0])
        dx = np.sign(p[1] - player[1])
        dlist.append((dist, dy, dx))

    dlist = sorted(dlist, key=lambda x: x[0])[:k]

    feats = []
    for dist, dy, dx in dlist:
        feats += [float(dist), float(dy), float(dx)]

    while len(feats) < 3 * k:
        feats += [10.0, 0.0, 0.0]

    return feats

def _safe_dist(d):
    return d if d is not None else 10


def _nearest_features(player, objs):

    pos, dist = nearest_object(player, objs)
    dy, dx = direction(player, pos)

    return [_safe_dist(dist), dy, dx]


def build_feature_vector(parsed, config="scobots_pruned"):

    target_dims = {
            "scobots_pruned": 14,
            "scobots_full": 39,
            "medium": 64,
            "large": 124,
            "exhaustive": 256,
        }
    player = parsed["player_pos"]
    objects = parsed["objects"]
    inventory = parsed["inventory"]

    trees = objects.get("TREE", [])
    water = objects.get("WATER", [])
    stone = objects.get("STONE", [])
    coal = objects.get("COAL", [])
    iron = objects.get("IRON", [])
    diamond = objects.get("DIAMOND", [])
    plant = objects.get("PLANT", [])
    ripe = objects.get("RIPE_PLANT", [])

    features = []

    cfg = CONCEPT_CONFIGS[config]

    object_classes = cfg["objects"]
    topk = cfg["topk"]
    include_inventory = cfg["include_inventory"]

    for obj in object_classes:

        objs = objects.get(obj, [])

        features += _nearest_features(player, objs)

        features += _count_features(objs)

        features += _adjacent_feature(player, objs)

        features += _topk_nearest_features(player, objs, k=topk)

    if include_inventory:
        features += list(inventory)
    
    features = np.array(features, dtype=np.float32)
    print(f"[INFO] {config} feature length = {len(features)}")
    return features