"""Pieces shared by the there-and-back episode and the waypoint-following route."""

import numpy as np

from ..config import to_dict
from ..render.depth import compute_zdepth_maps
from ..render.visibility import forward_leg_seen_masks

# The ``params`` block recorded on every episode. Spelled out rather than dumped
# from the config because it is a stored contract: it lands in dataset.json.
_SHAPING_PARAMS = ("advance_radius", "turn_thresh", "smooth_clearance", "round_iters")
_TOUR_PARAMS = (
    "tour_policy", "tour_temperature", "tour_detour_prob", "waypoint_jitter", "capture_radius",
)
_FOLLOW_PARAMS = ("waypoint_budget", "turn_sign", "unwedge")

EPISODE_PARAM_KEYS = _SHAPING_PARAMS + _TOUR_PARAMS + _FOLLOW_PARAMS
ROUTE_PARAM_KEYS = _SHAPING_PARAMS + _FOLLOW_PARAMS


def _params(traj, render, keys, **extra):
    """Build the episode ``params`` block from the configs that produced it."""
    values = to_dict(traj)
    out = {k: values[k] for k in keys}
    out["show_borders"] = bool(render.show_borders)
    out["show_targets"] = bool(render.show_targets)
    out["resolution"] = int(render.resolution)
    out.update(extra)
    return out


def _pad_segment(frames, positions, directions, target):
    """Hold the last frame to reach ``target`` frames; return the pad count.

    Safety-only: used just for the rare case where the env ends early.
    """
    pad = 0
    while 0 < len(frames) < target:
        frames.append(frames[-1].copy())
        positions.append(positions[-1].copy())
        directions.append(directions[-1].copy())
        pad += 1

    del frames[target:], positions[target:], directions[target:]
    return pad


def raycast_depth(maze_layout, agent_pos, agent_dir, render):
    """Ground-truth metric z-depth (cells, ``inf`` = sky) aligned with the frames."""
    return (
        compute_zdepth_maps(maze_layout, agent_pos, agent_dir, render)
        .cpu()
        .numpy()
        .astype(np.float32)
    )


def seen_masks(maze_layout, agent_pos, agent_dir, depth, render, n_forward):
    """Per-pixel forward-leg visibility codes (uint8) aligned with the frames.

    ``0`` = geometry the forward leg never observed, ``1`` = geometry it did,
    ``2`` = no geometry (sky or the blanked border ring). See
    :mod:`memorymaze_datagen.render.visibility`.
    """
    return (
        forward_leg_seen_masks(maze_layout, agent_pos, agent_dir, depth, render, n_forward)
        .cpu()
        .numpy()
    )
