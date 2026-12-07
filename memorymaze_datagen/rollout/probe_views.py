"""Teleport-rendered probe legs: the same forward leg, arbitrary query poses instead of a retrace.

Builds episodes whose forward leg matches the there-and-back retrieval sets (same seed -> same
maze, textures and forward leg) but whose "return" leg is a schedule of teleport-rendered probe
views (``MazeEnv.render_poses``): heading-rotated revisits of forward positions, a floor lattice,
or in-place rotation fans, for scoring novel-view synthesis with exact pose control.

Each probe pose is rendered as a short ``repeat``-frame segment walking into it along its heading
(the pose is the last frame). Lead-in frames may clip walls; score only the last frame.

The output episode dict is :func:`data.retrieval_webdataset.retrieval_sample_dict`-compatible with
``n_turn = 0`` and ``n_return = P * repeat``; probe metadata (kind, source forward frame, heading
offset per probe) is returned separately for the CLI to ride in the sample json.
"""

import logging

import numpy as np

from ..env.maze_env import MazeEnv
from ..env.textures import cell_textures
from ._common import raycast_depth, seen_masks
from .episode import rollout_episode

log = logging.getLogger(__name__)


def probe_schedule(fwd_pos, fwd_dir, maze_layout, kind, stride=8, headings_deg=(0, 90, 180),
                   n_rot=32, rot_positions=6):
    """Build the probe pose list ``(pos (P,2), yaw (P,), src_fwd_frame (P,), offset_deg (P,))``.

    Kinds:
      heading   every ``stride``-th forward frame revisited at ``headings_deg`` offsets from its
                original heading (0 = re-render the visited view, 180 ~= the reverse-leg case);
      lattice   the centre of every open floor cell, at ``headings_deg`` absolute headings
                (``src_fwd_frame = -1``);
      rotation  ``rot_positions`` forward frames (evenly spaced), each with an ``n_rot``-step
                full in-place rotation fan.
    """
    fwd_yaw = np.arctan2(fwd_dir[:, 1], fwd_dir[:, 0])
    if kind == "heading":
        src = np.arange(0, fwd_pos.shape[0], stride)
        pos = np.repeat(fwd_pos[src], len(headings_deg), axis=0)
        off = np.tile(np.asarray(headings_deg, dtype=np.float64), src.shape[0])
        yaw = np.repeat(fwd_yaw[src], len(headings_deg)) + np.deg2rad(off)
        return pos, yaw, np.repeat(src, len(headings_deg)), off

    if kind == "lattice":
        rows, cols = np.nonzero(maze_layout == 1)  # 1 = floor
        centers = np.stack([cols + 0.5, rows + 0.5], axis=-1)  # positions are (x, y)
        pos = np.repeat(centers, len(headings_deg), axis=0)
        off = np.tile(np.asarray(headings_deg, dtype=np.float64), centers.shape[0])
        return pos, np.deg2rad(off), np.full(pos.shape[0], -1, dtype=np.int64), off

    if kind == "rotation":
        src = np.linspace(0, fwd_pos.shape[0] - 1, rot_positions).astype(np.int64)
        off = np.tile(np.arange(n_rot) * (360.0 / n_rot), src.shape[0])
        pos = np.repeat(fwd_pos[src], n_rot, axis=0)
        yaw = np.repeat(fwd_yaw[src], n_rot) + np.deg2rad(off)
        return pos, yaw, np.repeat(src, n_rot), off

    raise ValueError(f"unknown probe kind: {kind}")


def rollout_probe_episode(seed, traj, render, probe):
    """One probe episode: the seed's real forward leg + a teleport-rendered probe leg.

    Args:
        seed: Episode seed; must match the retrieval set's seed for identical mazes/legs.
        traj: Trajectory config (drives the inner :func:`rollout_episode`).
        render: Render config.
        probe: Dict with ``kind``, ``stride``, ``headings_deg``, ``n_rot``, ``rot_positions``,
            ``step`` (lead-in cells/frame), ``repeat`` (frames per probe pose), ``fidelity_n``
            (forward poses to re-render for the teleport-vs-walked check, 0 to skip).

    Returns:
        ``(episode, meta)`` -- a ``retrieval_sample_dict``-compatible episode dict
        (``n_turn=0``), and the probe metadata dict for the sample json.
    """
    ep = rollout_episode(seed, traj, render, verbose=False)
    n_fwd = int(ep["n_forward"])
    fwd_pos = np.asarray(ep["agent_pos"][:n_fwd], dtype=np.float64)
    fwd_dir = np.asarray(ep["agent_dir"][:n_fwd], dtype=np.float64)

    # Rebuild the env at the same seed; maze and texture identity are asserted, so the teleport
    # renders are guaranteed to be of the same world the forward leg walked.
    env = MazeEnv(size=traj.size, seed=seed, render=render)
    obs = env.reset()
    assert (obs["maze_layout"] == ep["maze_layout"]).all(), "maze mismatch after env rebuild"
    cell_tex, _, _, _ = cell_textures(env)
    assert (cell_tex == ep["cell_texture"]).all(), "texture mismatch after env rebuild"

    pos, yaw, src, off = probe_schedule(
        fwd_pos, fwd_dir, ep["maze_layout"], probe["kind"], stride=int(probe["stride"]),
        headings_deg=tuple(probe["headings_deg"]), n_rot=int(probe["n_rot"]),
        rot_positions=int(probe["rot_positions"]),
    )

    # Micro-segments: walk INTO each anchor along its heading; the anchor is the last frame.
    rep, step = int(probe["repeat"]), float(probe["step"])
    u = np.stack([np.cos(yaw), np.sin(yaw)], axis=-1)
    lead = np.arange(rep - 1, -1, -1, dtype=np.float64)  # rep-1 .. 0 cells behind the anchor
    micro_pos = (pos[:, None] - step * lead[None, :, None] * u[:, None]).reshape(-1, 2)
    micro_dir = np.repeat(u, rep, axis=0)
    rgb_probe = env.render_poses(micro_pos, micro_dir)

    fidelity = None
    n_fid = int(probe.get("fidelity_n", 8))
    if n_fid > 0:  # teleport-vs-walked render agreement on real forward poses (soft gate)
        idx = np.linspace(0, n_fwd - 1, n_fid).astype(np.int64)
        re = env.render_poses(fwd_pos[idx], fwd_dir[idx]).astype(np.float32)
        walked = ep["rgb"][:n_fwd][idx].astype(np.float32)
        mse = float(np.mean((re / 255 - walked / 255) ** 2))
        fidelity = round(-10.0 * np.log10(max(mse, 1e-12)), 2)
        log.info("seed %d: teleport-vs-walked fidelity %.2f dB over %d poses", seed, fidelity, n_fid)

    agent_pos = np.concatenate([fwd_pos, micro_pos]).astype(np.float32)
    agent_dir = np.concatenate([fwd_dir, micro_dir]).astype(np.float32)
    rgb = np.concatenate([ep["rgb"][:n_fwd], rgb_probe]).astype(np.uint8)
    depth = raycast_depth(ep["maze_layout"], agent_pos, agent_dir, render)
    seen = (
        seen_masks(ep["maze_layout"], agent_pos, agent_dir, depth, render, n_fwd)
        if render.visibility.enabled
        else None
    )

    episode = {
        "rgb": rgb,
        "depth": depth,
        "agent_pos": agent_pos,
        "agent_dir": agent_dir,
        "maze_layout": ep["maze_layout"],
        "cell_texture": ep["cell_texture"],
        "texture_names": ep["texture_names"],
        "texture_kinds": ep["texture_kinds"],
        "texture_rgb": ep["texture_rgb"],
        "n_forward": n_fwd,
        "n_turn": 0,
        "n_return": int(rgb_probe.shape[0]),
        "n_stop": 0,
        "n_spin": 0,
        "end_pos_err": 0.0,
        "forward_cell_coverage": ep["forward_cell_coverage"],
        "seed": int(seed),
        "params": ep["params"],
        "padding": {"forward": 0, "return": 0},
        "stuck": ep["stuck"],  # describes the walked forward leg (the probe leg never walks)
    }
    if seen is not None:
        episode["seen_mask"] = seen

    meta = {
        "kind": probe["kind"],
        "repeat": rep,
        "step": step,
        "owner_index": rep - 1,  # index inside each micro-segment that is the probe pose
        "src_fwd_frame": [int(v) for v in src],
        "offset_deg": [float(v) for v in off],
        "teleport_fidelity_db": fidelity,
    }
    return episode, meta


if __name__ == "__main__":
    # Smoke test: one tiny heading-probe episode (needs MUJOCO_GL=egl on a GPU node).
    from ..config import RenderConfig, TrajectoryConfig, merge

    traj = merge(TrajectoryConfig, {"n_forward": 41, "n_turn": 21, "n_return": 41, "size": "15x15"})
    rend = merge(RenderConfig, {"show_borders": False, "show_targets": False})
    ep, meta = rollout_probe_episode(
        1000, traj, rend,
        {"kind": "heading", "stride": 8, "headings_deg": [0, 90, 180], "n_rot": 32,
         "rot_positions": 6, "step": 0.08, "repeat": 4, "fidelity_n": 4},
    )
    print({k: getattr(v, "shape", v) for k, v in ep.items() if k not in ("params", "stuck")})
    print(meta["kind"], len(meta["src_fwd_frame"]), "probes; fidelity", meta["teleport_fidelity_db"])
