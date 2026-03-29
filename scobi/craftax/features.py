"""
features.py

Builds the concept bottleneck vector Φ from parsed Craftax state.

Every block function returns (vals, labels) together.
_add() asserts equal length — dimension mismatches are caught at import time.

Approximate dims per config (with 7-dim nearest_relation, 4-dim topk slots):
    scobots_pruned  :  ~25  (survival + 2 resources + zombie nearest)
    scobots_full    :  ~85  (+ full resources + inventory + preconditions)
    medium          : ~120  (+ urgency + full threat + topk resources)
    large           : ~155  (+ topk mobs + more resource classes)
    exhaustive      :  all blocks combined

Run verify_features.py to get exact per-config counts.
"""

import numpy as np

from scobi.craftax.relations import (
    nearest_relation,
    topk_relation,
    mob_threat_relation,
    arrow_threat_relation,
    crafting_preconditions,
    survival_urgency,
    nearest_object,
)


# ---------------------------------------------------------------------------
# Accumulator
# ---------------------------------------------------------------------------

def _add(V, L, vals, labels):
    assert len(vals) == len(labels), (
        f"Block length mismatch: {len(vals)} vals vs {len(labels)} labels.\n"
        f"  labels={labels}\n  vals={vals}"
    )
    V.extend(vals)
    L.extend(labels)


# ---------------------------------------------------------------------------
# Concept blocks — each returns (vals, labels)
# ---------------------------------------------------------------------------

def _player_stats_block(stats):
    """4 dims: normalized survival stats."""
    vals = [
        stats.get("health", 0.0) / 9.0,
        stats.get("food",   0.0) / 9.0,
        stats.get("drink",  0.0) / 9.0,
        stats.get("energy", 0.0) / 9.0,
    ]
    labels = ["player.health", "player.food",
              "player.drink",  "player.energy"]
    return vals, labels


def _light_level_block(stats):
    """1 dim: day/night signal."""
    return [stats.get("light_level", 1.0)], ["env.light_level"]


def _inventory_block(inventory):
    """12 dims: raw inventory counts normalized to [0,1]."""
    fields = [
        "wood", "stone", "coal", "iron", "diamond", "sapling",
        "wood_pickaxe", "stone_pickaxe", "iron_pickaxe",
        "wood_sword",   "stone_sword",   "iron_sword",
    ]
    tool_fields = {"wood_pickaxe", "stone_pickaxe", "iron_pickaxe",
                    "wood_sword",   "stone_sword",   "iron_sword"}
    vals = [
        min(float(inventory.get(f, 0.0)), 1.0) if f in tool_fields
        else min(inventory.get(f, 0.0) / 9.0, 1.0)
        for f in fields
    ]
    labels = [f"inventory.{f}" for f in fields]
    return vals, labels


def _precondition_block(inventory, objects, player_pos):
    """9 dims: boolean can-craft/can-mine concepts."""
    tp  = objects.get("CRAFTING_TABLE", [])
    fp  = objects.get("FURNACE", [])
    _, td = nearest_object(player_pos, tp)
    _, fd = nearest_object(player_pos, fp)
    near_table   = td is not None and td <= 1
    near_furnace = fd is not None and fd <= 1
    return crafting_preconditions(inventory, near_table, near_furnace)


def _resource_block(player_pos, objects, classes):
    """7 dims per class via nearest_relation."""
    V, L = [], []
    for cls in classes:
        v, l = nearest_relation(player_pos, objects.get(cls, []),
                                name=f"res.{cls}")
        _add(V, L, v, l)
    return V, L


def _topk_resource_block(player_pos, objects, classes, k=2):
    """4*k dims per class via topk_relation."""
    V, L = [], []
    for cls in classes:
        v, l = topk_relation(player_pos, objects.get(cls, []),
                             name=f"res.{cls}", k=k)
        _add(V, L, v, l)
    return V, L


def _threat_block(player_pos, mobs, arrows, include_arrows=True):
    """
    8 dims per mob type (zombie, skeleton, cow) + 6 dims for arrows.
    Total: 24 (without arrows) or 30 (with arrows).
    """
    V, L = [], []
    for mob_name, melee, smin, smax in [
        ("zombies",   1, 99, 99),
        ("skeletons", 1,  4,  5),
        ("cows",      1, 99, 99),
    ]:
        v, l = mob_threat_relation(
            player_pos,
            mobs.get(mob_name, {}),
            name=mob_name[:-1],
            melee_range=melee,
            shoot_min=smin,
            shoot_max=smax,
        )
        _add(V, L, v, l)
    if include_arrows:
        v, l = arrow_threat_relation(player_pos, arrows)
        _add(V, L, v, l)
    return V, L


def _topk_mob_block(player_pos, mobs, k=2):
    """4*k dims per mob type — top-k alive positions."""
    V, L = [], []
    for mob_name in ["zombies", "skeletons", "cows"]:
        mob      = mobs.get(mob_name, {})
        masks    = mob.get("masks",     [])
        positions= mob.get("positions", [])
        alive    = [positions[i] for i in range(len(masks)) if masks[i]]
        v, l = topk_relation(player_pos, alive,
                             name=mob_name[:-1], k=k)
        _add(V, L, v, l)
    return V, L


# ---------------------------------------------------------------------------
# Resource class lists
# ---------------------------------------------------------------------------

_PRUNED_RESOURCES = ["TREE", "WATER"]

_FULL_RESOURCES = [
    "TREE", "WATER", "STONE", "COAL", "IRON", "DIAMOND",
    "RIPE_PLANT", "CRAFTING_TABLE", "FURNACE",
]

_LARGE_RESOURCES = _FULL_RESOURCES + ["PLANT", "LAVA", "GRASS"]


# ---------------------------------------------------------------------------
# Config builder
# ---------------------------------------------------------------------------

def _build(parsed, config):
    player_pos = parsed["player_pos"]
    stats      = parsed.get("player_stats", {})
    inventory  = parsed.get("inventory",    {})
    objects    = parsed.get("objects",      {})
    mobs       = parsed.get("mobs",         {})
    arrows     = parsed.get("arrows",       {})

    V, L = [], []

    def add(v, l):
        _add(V, L, v, l)

    # ----------------------------------------------------------------
    # scobots_pruned  — 25 dims
    # Minimal viable bottleneck: survival + 2 resources + zombie threat
    # ----------------------------------------------------------------
    if config == "scobots_pruned":
        add(*_player_stats_block(stats))                          # 4
        add(*_resource_block(player_pos, objects,
                              _PRUNED_RESOURCES))                  # 2*7=14
        # zombie only, nearest relation (7 dims)
        z = mobs.get("zombies", {})
        alive_z = [mobs["zombies"]["positions"][i]
                   for i in range(len(mobs.get("zombies",{})
                                      .get("masks",[])))
                   if mobs["zombies"]["masks"][i]] \
                  if mobs.get("zombies") else []
        add(*nearest_relation(player_pos, alive_z, name="zombie"))# 7
        return V, L                                               # → 25

    # ----------------------------------------------------------------
    # scobots_full  — 85 dims
    # Full resource set + inventory + preconditions + zombie+skeleton
    # ----------------------------------------------------------------
    if config == "scobots_full":
        add(*_player_stats_block(stats))                          # 4
        add(*_resource_block(player_pos, objects,
                              _FULL_RESOURCES))                    # 9*7=63
        add(*_inventory_block(inventory))                         # 12
        add(*_precondition_block(inventory, objects, player_pos)) # 9
        # threat: zombie + skeleton only (no arrows, no cows)
        for mob_name, melee, smin, smax in [
            ("zombies",   1, 99, 99),
            ("skeletons", 1,  4,  5),
        ]:
            v, l = mob_threat_relation(
                player_pos, mobs.get(mob_name, {}),
                name=mob_name[:-1],
                melee_range=melee, shoot_min=smin, shoot_max=smax,
            )
            add(v, l)                                             # 2*8=16
        return V, L                                               # → 104

    # ----------------------------------------------------------------
    # medium  — 130 dims
    # + urgency + full threat (arrows) + top-k key resources
    # ----------------------------------------------------------------
    if config == "medium":
        add(*_player_stats_block(stats))                          # 4
        add(*_light_level_block(stats))                           # 1
        add(*_resource_block(player_pos, objects,
                              _FULL_RESOURCES))                    # 63
        add(*_topk_resource_block(player_pos, objects,
                                   ["TREE", "WATER", "STONE"], k=2)) # 3*8=24
        add(*_inventory_block(inventory))                         # 12
        add(*_precondition_block(inventory, objects, player_pos)) # 9
        add(*_threat_block(player_pos, mobs, arrows,
                           include_arrows=True))                   # 30
        add(*survival_urgency(stats))                             # 8
        return V, L                                               # → 151

    # ----------------------------------------------------------------
    # large  — 175 dims
    # + top-k mobs + more resource classes
    # ----------------------------------------------------------------
    if config == "large":
        add(*_player_stats_block(stats))                          # 4
        add(*_light_level_block(stats))                           # 1
        add(*_resource_block(player_pos, objects,
                              _LARGE_RESOURCES))                   # 12*7=84
        add(*_topk_resource_block(player_pos, objects,
                                   ["TREE","WATER","STONE","IRON"],
                                   k=2))                          # 4*8=32
        add(*_inventory_block(inventory))                         # 12
        add(*_precondition_block(inventory, objects, player_pos)) # 9
        add(*_threat_block(player_pos, mobs, arrows,
                           include_arrows=True))                   # 30
        add(*survival_urgency(stats))                             # 8
        add(*_topk_mob_block(player_pos, mobs, k=2))              # 3*8=24
        return V, L                                               # → 204

    # ----------------------------------------------------------------
    # exhaustive — everything
    # ----------------------------------------------------------------
    if config == "exhaustive":
        add(*_player_stats_block(stats))
        add(*_light_level_block(stats))
        add(*_resource_block(player_pos, objects, _LARGE_RESOURCES))
        add(*_topk_resource_block(player_pos, objects,
                                   _FULL_RESOURCES, k=3))
        add(*_inventory_block(inventory))
        add(*_precondition_block(inventory, objects, player_pos))
        add(*_threat_block(player_pos, mobs, arrows, include_arrows=True))
        add(*survival_urgency(stats))
        add(*_topk_mob_block(player_pos, mobs, k=3))
        return V, L

    raise ValueError(
        f"Unknown config: {config!r}. "
        f"Choose from: scobots_pruned, scobots_full, medium, large, exhaustive"
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_feature_vector_with_labels(parsed, config="scobots_pruned"):
    """Primary entry point. Returns (np.float32 array, list[str])."""
    vals, labels = _build(parsed, config)
    return np.array(vals, dtype=np.float32), labels


def build_feature_vector(parsed, config="scobots_pruned"):
    """Convenience — returns only the feature array."""
    feats, _ = build_feature_vector_with_labels(parsed, config)
    return feats


def get_concept_labels(config="scobots_pruned"):
    """Return labels using a zero dummy state (no live env needed)."""
    dummy = {
        "player_pos":   (4, 5),
        "player_stats": {"health": 9.0, "food": 9.0, "drink": 9.0,
                         "energy": 9.0, "is_sleeping": 0.0, "light_level": 1.0},
        "inventory":    {},
        "objects":      {},
        "mobs": {
            "zombies":   {"positions":[], "health":[], "masks":[], "cooldowns":[]},
            "skeletons": {"positions":[], "health":[], "masks":[], "cooldowns":[]},
            "cows":      {"positions":[], "health":[], "masks":[], "cooldowns":[]},
        },
        "arrows": {"positions":[], "directions":[], "masks":[]},
    }
    _, labels = build_feature_vector_with_labels(dummy, config)
    return labels
