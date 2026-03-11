import copy

def perturb_ball_position(state_dict, dx=0.0, dy=0.0):
    """
    Perturb ball x,y coordinates inside neuro-symbolic state.
    Assumes state_dict['objects'] contains object entries with name 'ball'.
    """

    new_state = copy.deepcopy(state_dict)

    for obj in new_state.get("objects", []):
        if obj.get("name") == "ball":
            obj["x"] += dx
            obj["y"] += dy

    return new_state
