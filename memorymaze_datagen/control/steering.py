"""Heading math and the discrete steering policy toward a waypoint."""

import numpy as np


def heading_angle(dir_vec):
    """Return heading as an angle in radians from an agent_dir unit vector."""
    return np.arctan2(dir_vec[1], dir_vec[0])


def angle_to(target_vec):
    """Return the angle in radians of a 2-vector in grid coordinates."""
    return np.arctan2(target_vec[1], target_vec[0])


def wrap(a):
    """Wrap an angle to [-pi, pi]."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def choose_action(
    agent_pos, agent_dir, target_pos, turn_thresh=1.0, fine_thresh=0.12, turn_sign=+1
):
    """Return a discrete action that steers the agent toward target_pos.

    Actions: 0 noop, 1 forward, 2 left, 3 right, 4 forward_left,
    5 forward_right.

    The agent keeps moving forward while turning (forward+turn) for all but the
    sharpest errors, so corners come out as curves rather than stop-and-pivot.
    Only past ``turn_thresh`` (near a reversal) does it stop and spin in place.

    Args:
        agent_pos: Current agent position in grid coordinates.
        agent_dir: Current agent heading as a 2-vector.
        target_pos: Target position in grid coordinates.
        turn_thresh: Above this absolute heading error (radians) the agent
            turns in place rather than driving forward. ~57 deg so ordinary
            corner turns curve (forward+turn); only sharp turns pivot.
        fine_thresh: Between fine_thresh and turn_thresh the agent drives
            forward while turning.
        turn_sign: Flip to -1 if left/right are reversed for the axis
            convention (verified +1 for this env).

    Returns:
        The discrete action index to apply.
    """
    to_target = np.asarray(target_pos) - np.asarray(agent_pos)
    desired = angle_to(to_target)
    current = heading_angle(agent_dir)
    err = wrap(desired - current) * turn_sign  # signed heading error

    if abs(err) > turn_thresh:
        return 2 if err > 0 else 3  # left / right (in-place turn)
    elif abs(err) > fine_thresh:
        return 4 if err > 0 else 5  # forward_left / forward_right
    else:
        return 1  # forward
