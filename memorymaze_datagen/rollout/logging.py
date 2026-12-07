"""Write a machine-readable JSON log of a trajectory and its stuck analysis."""

import json

import numpy as np

from .stuck import analyze_stuck


def write_trajectory_log(path, ep):
    """Write a machine-readable JSON log of the trajectory and its stuck analysis.

    Contains the per-frame pose, the N/K/M structure, the hyperparameters used,
    and the :func:`analyze_stuck` report (with the located stuck runs), so
    downstream tooling can flag or filter episodes where the agent got wedged.
    """
    pos = np.asarray(ep["agent_pos"])
    stuck = ep.get("stuck") or analyze_stuck(pos, ep["agent_dir"])

    log = {
        "seed": int(ep["seed"]),
        "n_frames": int(pos.shape[0]),
        "structure": {
            "n_forward": int(ep["n_forward"]),
            "n_turn": int(ep["n_turn"]),
            "n_return": int(ep["n_return"]),
            "n_stop": int(ep.get("n_stop", 0)),
            "n_spin": int(ep.get("n_spin", 0)),
        },
        "padding": ep.get("padding", {}),
        "params": ep.get("params", {}),
        "stuck": stuck,
        "trajectory": {
            "agent_pos": np.round(pos, 4).tolist(),
            "agent_dir": np.round(np.asarray(ep["agent_dir"]), 4).tolist(),
        },
    }

    with open(path, "w") as f:
        json.dump(log, f)

    return stuck
