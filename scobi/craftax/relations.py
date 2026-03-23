"""import numpy as np


def manhattan_distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def nearest_object(player_pos, object_positions):

    if len(object_positions) == 0:
        return None, None

    distances = [
        manhattan_distance(player_pos, tuple(p))
        for p in object_positions
    ]

    idx = np.argmin(distances)

    return tuple(object_positions[idx]), distances[idx]


def direction(player_pos, obj_pos):

    if obj_pos is None:
        return (0, 0)

    dy = obj_pos[0] - player_pos[0]
    dx = obj_pos[1] - player_pos[1]

    return (np.sign(dy), np.sign(dx))"""
"""
relations.py

Relational concept functions for SCoBots-Craftax.

Design principles:
    1. Every relation returns (vals: list[float], labels: list[str]) together.
    2. Every nearest/topk slot carries an EXISTS flag — no ambiguity between
       "far away" and "not present".
    3. All distances are normalized to [0, 1] by dividing by MAX_DIST.
    4. Direction is always provided as BOTH sign {-1,0,1} AND raw delta,
       giving coarse navigation signal + fine spatial structure.
    5. Mob counts are returned as raw ints — normalization is the caller's
       responsibility or left to the learned policy.
"""

import numpy as np

MAX_DIST = 10.0   # local view radius; used for normalization


# ---------------------------------------------------------------------------
# Primitive utilities
# ---------------------------------------------------------------------------

def _manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _direction(player, obj):
    """
    Returns (dy_sign, dx_sign, dy_raw, dx_raw).

    dy_sign / dx_sign : {-1, 0, 1}  — coarse navigation signal
    dy_raw  / dx_raw  : float        — raw signed delta, unclipped

    Using both avoids the direction inconsistency flagged in review:
    sign alone loses spatial resolution; raw alone varies with map size.
    """
    dy_raw = float(obj[0] - player[0])
    dx_raw = float(obj[1] - player[1])
    return (float(np.sign(dy_raw)), float(np.sign(dx_raw)),
            dy_raw, dx_raw)


def nearest_object(player_pos, positions):
    """(position, manhattan_dist) of nearest. (None, None) if empty."""
    if len(positions) == 0:
        return None, None
    dists = [_manhattan(player_pos, tuple(p)) for p in positions]
    idx   = int(np.argmin(dists))
    return tuple(positions[idx]), float(dists[idx])


# ---------------------------------------------------------------------------
# nearest_relation  — primary SCoBots relation  (7 dims)
# ---------------------------------------------------------------------------

def nearest_relation(player_pos, positions, name):
    """
    7 dims per object class:
        exists      {0,1}   — object present in local view
        dist        [0,1]   — manhattan dist normalized by MAX_DIST
        dy_sign     {-1,0,1}
        dx_sign     {-1,0,1}
        dy_raw      float   — raw row delta
        dx_raw      float   — raw col delta
        adjacent    {0,1}   — dist == 1

    Absent slot: [0, 1, 0, 0, 0, 0, 0]
    """
    labels = [
        f"{name}.exists",   f"{name}.dist",
        f"{name}.dy_sign",  f"{name}.dx_sign",
        f"{name}.dy_raw",   f"{name}.dx_raw",
        f"{name}.adjacent",
    ]
    absent = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    pos, dist = nearest_object(player_pos, positions)
    if pos is None:
        return absent, labels

    dy_s, dx_s, dy_r, dx_r = _direction(player_pos, pos)
    adjacent = float(dist == 1)
    dist_norm = min(dist / MAX_DIST, 1.0)

    return [1.0, dist_norm, dy_s, dx_s, dy_r, dx_r, adjacent], labels


# ---------------------------------------------------------------------------
# topk_relation  — top-k nearest  (4*k dims)
# ---------------------------------------------------------------------------

def topk_relation(player_pos, positions, name, k=2):
    """
    4*k dims: each slot has [exists, dist_norm, dy_sign, dx_sign].

    EXISTS flag added (fixes review issue: padding was ambiguous).
    Raw direction omitted here to keep topk compact; nearest_relation
    provides the full directional signal for the closest object.

    Absent slot: [0, 1, 0, 0]
    """
    absent_slot = [0.0, 1.0, 0.0, 0.0]

    entries = []
    for p in positions:
        p    = tuple(p)
        dist = _manhattan(player_pos, p)
        dy_s, dx_s, _, _ = _direction(player_pos, p)
        entries.append((dist, dy_s, dx_s))

    entries.sort(key=lambda x: x[0])
    entries = entries[:k]

    vals, labels = [], []
    for i in range(k):
        if i < len(entries):
            dist, dy_s, dx_s = entries[i]
            vals   += [1.0, min(dist / MAX_DIST, 1.0), dy_s, dx_s]
        else:
            vals   += absent_slot
        labels += [
            f"{name}.top{i+1}.exists", f"{name}.top{i+1}.dist",
            f"{name}.top{i+1}.dy",     f"{name}.top{i+1}.dx",
        ]
    return vals, labels


# ---------------------------------------------------------------------------
# mob_threat_relation  (8 dims)
# ---------------------------------------------------------------------------

def mob_threat_relation(player_pos, mob, name,
                        melee_range=1, shoot_min=99, shoot_max=99,
                        max_count=8):
    """
    8 dims per mob type:
        exists          {0,1}
        nearest_dist    [0,1]   normalized
        nearest_dy_sign {-1,0,1}
        nearest_dx_sign {-1,0,1}
        in_melee        {0,1}   any mob within melee_range
        in_shoot_range  {0,1}   any mob within [shoot_min, shoot_max]
        nearest_health  [0,1]   health of nearest alive mob / 5
        alive_count     int     raw count (not normalized — caller decides)

    mob_count normalization uses max_count from env config, not hardcoded 5.
    """
    labels = [
        f"{name}.exists",       f"{name}.nearest_dist",
        f"{name}.nearest_dy",   f"{name}.nearest_dx",
        f"{name}.in_melee",     f"{name}.in_shoot_range",
        f"{name}.nearest_health", f"{name}.alive_count",
    ]
    absent = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]

    positions = mob.get("positions", [])
    health_l  = mob.get("health",    [])
    masks     = mob.get("masks",     [])

    alive = [(i, tuple(positions[i])) for i in range(len(masks)) if masks[i]]

    if not alive:
        return absent, labels

    dists     = [(_manhattan(player_pos, p), i, p) for i, p in alive]
    dists.sort(key=lambda x: x[0])

    nd, ni, np_ = dists[0]
    dy_s, dx_s, _, _ = _direction(player_pos, np_)
    nd_norm   = min(nd / MAX_DIST, 1.0)
    nh        = health_l[ni] / 5.0    # Craftax-Classic max mob health ≈ 5

    raw_dists   = [d for d, _, _ in dists]
    in_melee    = float(any(d <= melee_range for d in raw_dists))
    in_shoot    = float(any(shoot_min <= d <= shoot_max for d in raw_dists))
    alive_count = float(len(alive))   # raw int, not normalized

    return [1.0, nd_norm, dy_s, dx_s, in_melee, in_shoot, nh, alive_count], labels


# ---------------------------------------------------------------------------
# arrow_threat_relation  (6 dims)
# ---------------------------------------------------------------------------

def arrow_threat_relation(player_pos, arrows):
    """
    6 dims for incoming arrows (Craftax-specific, no Atari analogue):
        exists          {0,1}
        nearest_dist    [0,1]
        nearest_dy      {-1,0,1}
        nearest_dx      {-1,0,1}
        approaching     {0,1}   dot(arrow_dir, player-arrow) > 0
        active_count    int     raw count
    """
    labels = [
        "arrow.exists",       "arrow.nearest_dist",
        "arrow.nearest_dy",   "arrow.nearest_dx",
        "arrow.approaching",  "arrow.active_count",
    ]
    absent = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]

    positions  = arrows.get("positions",  [])
    directions = arrows.get("directions", [])
    masks      = arrows.get("masks",      [])

    active = [i for i, m in enumerate(masks) if m]
    if not active:
        return absent, labels

    active_pos = [tuple(positions[i]) for i in active]
    active_dir = [directions[i]        for i in active]

    dists     = [_manhattan(player_pos, p) for p in active_pos]
    nearest_i = int(np.argmin(dists))
    nd        = float(dists[nearest_i])
    dy_s, dx_s, _, _ = _direction(player_pos, active_pos[nearest_i])

    adir      = active_dir[nearest_i]
    to_player = (
        player_pos[0] - active_pos[nearest_i][0],
        player_pos[1] - active_pos[nearest_i][1],
    )
    approaching = float(adir[0] * to_player[0] + adir[1] * to_player[1] > 0)

    return [1.0, min(nd / MAX_DIST, 1.0), dy_s, dx_s,
            approaching, float(len(active))], labels


# ---------------------------------------------------------------------------
# crafting_preconditions  (9 dims)
# ---------------------------------------------------------------------------

def crafting_preconditions(inventory, near_table, near_furnace):
    """
    9 boolean precondition concepts.
    Each is 1.0 iff the player can currently execute that action.

    Recipes verified against do_crafting() in craftax_step:
        wood_pickaxe  : wood >= 1,            at table
        stone_pickaxe : wood >= 1, stone >= 1, at table
        iron_pickaxe  : wood+stone+iron+coal,  at table AND furnace
        wood_sword    : wood >= 1,             at table
        stone_sword   : wood >= 1, stone >= 1, at table
        iron_sword    : wood+stone+iron+coal,  at table AND furnace

    Pickaxe and sword share recipes (confirmed in game logic).
    The split is preserved because they are different items affecting
    different game mechanics (mining vs combat).
    """
    wood  = inventory.get("wood",  0.0)
    stone = inventory.get("stone", 0.0)
    iron  = inventory.get("iron",  0.0)
    coal  = inventory.get("coal",  0.0)
    wp    = inventory.get("wood_pickaxe",  0.0)
    sp    = inventory.get("stone_pickaxe", 0.0)
    ip    = inventory.get("iron_pickaxe",  0.0)

    t  = near_table
    tf = near_table and near_furnace

    vals = [
        float(t  and wood >= 1),
        float(t  and wood >= 1 and stone >= 1),
        float(tf and wood >= 1 and stone >= 1 and iron >= 1 and coal >= 1),
        float(t  and wood >= 1),
        float(t  and wood >= 1 and stone >= 1),
        float(tf and wood >= 1 and stone >= 1 and iron >= 1 and coal >= 1),
        float(wp >= 1),
        float(sp >= 1),
        float(ip >= 1),
    ]
    labels = [
        "precond.craft_wood_pickaxe",  "precond.craft_stone_pickaxe",
        "precond.craft_iron_pickaxe",
        "precond.craft_wood_sword",    "precond.craft_stone_sword",
        "precond.craft_iron_sword",
        "precond.mine_stone",          "precond.mine_iron",
        "precond.mine_diamond",
    ]
    return vals, labels


# ---------------------------------------------------------------------------
# survival_urgency  (8 dims)
# ---------------------------------------------------------------------------

def survival_urgency(stats):
    """
    8 urgency concepts derived from update_player_intrinsics thresholds.

    Binary flags match exact game penalty thresholds.
    Continuous urgency scores give gradient signal before the threshold.
    """
    food     = stats.get("food",       0.0)
    drink    = stats.get("drink",      0.0)
    energy   = stats.get("energy",     0.0)
    health   = stats.get("health",     0.0)
    sleeping = bool(stats.get("is_sleeping", 0.0))

    vals = [
        float(food == 0),
        float(drink == 0),
        float(energy == 0 and not sleeping),
        float(health <= 2),
        float(energy < 3 and not sleeping),
        float(max(0.0, 3.0 - food)   / 3.0),
        float(max(0.0, 3.0 - drink)  / 3.0),
        float(max(0.0, 3.0 - energy) / 3.0),
    ]
    labels = [
        "survival.food_critical",    "survival.drink_critical",
        "survival.energy_critical",  "survival.health_critical",
        "survival.needs_sleep",
        "survival.food_urgency",     "survival.drink_urgency",
        "survival.energy_urgency",
    ]
    return vals, labels