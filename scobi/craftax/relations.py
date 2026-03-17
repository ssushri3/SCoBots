import numpy as np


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

    return (np.sign(dy), np.sign(dx))