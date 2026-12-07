"""Roll out one forward-only episode split into a prefix and a continuation.

One continuous walk of ``n_prefix + n_continuation`` frames is cut in two: the
prefix is the context a model is given, the continuation is what it has to extend
into. There is no turn block, so the continuation mixes corridors the prefix
already observed with maze it has never seen; ``seen_mask`` labels which, against
the prefix frames.

The episode dict matches :func:`rollout.episode.rollout_episode` with ``n_turn = 0``
and the prefix/continuation lengths as ``n_forward`` / ``n_return``, so it is
stored with the retrieval legs layout (``turn`` empty).
"""

import logging

import numpy as np

from ..control.motion import follow_for_frames
from ..env.maze_env import MazeEnv
from ..env.textures import cell_textures
from ..planning.grid import cell_coverage
from ..planning.route import plan_route
from ._common import EPISODE_PARAM_KEYS, _pad_segment, _params, raycast_depth, seen_masks
from .stuck import analyze_stuck

log = logging.getLogger(__name__)


def rollout_reasoning_episode(seed, traj, render, verbose=True):
    """Roll out one forward-only episode of exactly ``n_prefix + n_continuation`` frames.

    Plans an exploratory route, walks it as a single continuous leg, and splits the
    result at the prefix boundary. Captures the egocentric RGB, per-frame pose, a
    raycast metric depth map (in cells, ``inf`` = sky), and -- when
    ``render.visibility.enabled`` -- the per-pixel ``seen_mask`` of the continuation
    against the prefix.

    The prefix length is ``traj.n_forward`` and the continuation length
    ``traj.n_return``; ``traj.n_turn`` must be 0, since a reasoning episode has no
    rotation block (see ``configs/trajectory/reasoning.yaml``).

    Args:
        seed: Maze/episode random seed.
        traj: Trajectory config -- the maze size, the prefix/continuation frame
            budget, the planner and the motion shaping
            (:class:`config.TrajectoryConfig`).
        render: Render config -- resolution, target border, camera and depth
            raycast (:class:`config.RenderConfig`).
        verbose: Log per-episode progress.

    Returns:
        The episode dict :func:`rollout.episode.rollout_episode` returns, with
        ``n_turn = 0``, ``n_forward`` the prefix length and ``n_return`` the
        continuation length (T = their sum).

    Raises:
        ValueError: If ``traj.n_turn`` is nonzero, or either leg is empty.
    """
    if traj.n_turn:
        raise ValueError(
            f"a reasoning episode has no rotation block, got trajectory.n_turn={traj.n_turn}; "
            "use trajectory=reasoning (or set trajectory.n_turn=0)"
        )
    if traj.n_forward < 1 or traj.n_return < 1:
        raise ValueError(
            "both legs need at least one frame, got prefix (trajectory.n_forward)="
            f"{traj.n_forward}, continuation (trajectory.n_return)={traj.n_return}"
        )

    # The whole walk is one leg, so size the planned route to the total budget --
    # halving it (as the there-and-back does, where the return retraces) would hand
    # the tail of the continuation to _extend_route's random hops instead of the
    # configured tour policy.
    route_cells = max(30, (traj.n_forward + traj.n_return) // 2)
    best = None
    for attempt in range(traj.max_stuck_retries + 1):
        ep = _rollout_once(seed, traj, render, route_cells, attempt)
        st = ep["stuck"]

        if verbose:
            last = "OK" if not st["stuck"] or attempt == traj.max_stuck_retries else "STUCK-retry"
            log.info(
                "seed %d: %d frames (prefix=%d cont=%d), pad=%s, prefix coverage=%.2f, "
                "stuck=%s (stationary=%s), %s",
                seed,
                ep["rgb"].shape[0],
                ep["n_forward"],
                ep["n_return"],
                ep["padding"],
                ep["forward_cell_coverage"],
                st["stuck"],
                st["stationary_frac"],
                last,
            )

        # Keep the least-stuck roll: prefer not-stuck, then lower stationary_frac.
        key = (st["stuck"], st["stationary_frac"])
        if best is None or key < best[0]:
            best = (key, ep)
        if not st["stuck"]:
            break
        route_cells += 20

    return best[1]


def _rollout_once(seed, traj, render, route_cells, attempt):
    """Run one exact prefix/continuation rollout (see rollout_reasoning_episode).

    Every argument is required: a forgotten one must be a TypeError here, not a
    silent fall back to a default that quietly renders the wrong dataset.
    """
    n_prefix, n_cont = traj.n_forward, traj.n_return
    n_total = n_prefix + n_cont
    smooth_clearance = traj.smooth_clearance
    # The env has to outlast the whole walk, or memory_maze's per-size step limit ends
    # the episode mid-leg and the rest is padded with a frozen frame.
    env = MazeEnv(size=traj.size, seed=seed, render=render, min_steps=n_total)
    obs = env.reset()
    start_pos, start_dir = obs["agent_pos"].copy(), obs["agent_dir"].copy()
    maze_layout = obs["maze_layout"].copy()  # constant for the episode
    # Unrecoverable once frames are stored, so capture it as a label (see env.textures).
    cell_tex, tex_names, tex_kinds, tex_rgb = cell_textures(env)

    # Per-seed RNG: reproducible route per seed, diverse across seeds. A stuck
    # re-roll (attempt > 0) mixes in the attempt to draw a genuinely different route.
    rng = np.random.default_rng(seed if attempt == 0 else [seed, attempt])
    route = plan_route(
        obs,
        method=traj.method,
        min_cells=route_cells,
        rng=rng,
        tour_temperature=traj.tour_temperature,
        tour_detour_prob=traj.tour_detour_prob,
        tour_policy=traj.tour_policy,
        waypoint_jitter=traj.waypoint_jitter,
        smooth_clearance=smooth_clearance,
        round_iters=traj.round_iters,
        qp_margin=traj.qp_margin,
    )

    # One continuous walk over the whole budget -- the split is a slice, not a state
    # change, so nothing in the agent's motion marks the prefix boundary.
    frames = [obs["image"].copy()]
    positions = [start_pos]
    directions = [start_dir]
    obs, f, p, d = follow_for_frames(
        env,
        obs,
        route,
        n_total - 1,
        maze_layout,
        rng,
        traj,
        jitter=traj.waypoint_jitter,
        clearance=smooth_clearance,
    )
    frames += f
    positions += p
    directions += d
    pad = _pad_segment(frames, positions, directions, n_total)

    rgb = np.asarray(frames, dtype=np.uint8)
    agent_pos = np.asarray(positions, dtype=np.float32)
    agent_dir = np.asarray(directions, dtype=np.float32)
    assert len(rgb) == n_total

    depth = raycast_depth(maze_layout, agent_pos, agent_dir, render)

    # Which pixels of the continuation show maze the prefix already saw. Same
    # reprojection pass the there-and-back uses, pointed at the prefix boundary.
    seen_mask = (
        seen_masks(maze_layout, agent_pos, agent_dir, depth, render, n_prefix)
        if render.visibility.enabled
        else None
    )

    # Stuck analysis over genuine locomotion only. There is no rotation block to
    # exclude here -- just the rare safety padding at the very end.
    active = np.ones(n_total, dtype=bool)
    if pad:
        active[n_total - pad :] = False

    episode = {
        "rgb": rgb,
        "depth": depth,
        "agent_pos": agent_pos,
        "agent_dir": agent_dir,
        "maze_layout": maze_layout.astype(np.uint8),
        "cell_texture": cell_tex,
        "texture_names": tex_names,
        "texture_kinds": tex_kinds,
        "texture_rgb": tex_rgb,
        # Prefix | continuation, reported under the there-and-back's key names so the
        # retrieval encoder and its consumers read this episode unchanged.
        "n_forward": n_prefix,
        "n_turn": 0,
        "n_return": n_cont,
        "n_stop": 0,
        "n_spin": 0,
        # Share of the maze the prefix walked -- what the model is given, and so the
        # bound on what it could recall (the continuation must not inflate it).
        "forward_cell_coverage": round(cell_coverage(maze_layout, positions[:n_prefix]), 3),
        "seed": int(seed),
        "params": _params(traj, render, EPISODE_PARAM_KEYS),
        # Keyed "return" for schema parity; the pad only ever lands at the episode end.
        "padding": {"forward": 0, "return": pad},
        "stuck": analyze_stuck(agent_pos, agent_dir, active=active),
    }
    # Absent rather than None when disabled: downstream keys off its presence, the
    # way the schema already keys off whether depth was stored.
    if seen_mask is not None:
        episode["seen_mask"] = seen_mask

    return episode


if __name__ == "__main__":
    # Smoke test: one short episode, checking the leg split and the mask reference.
    #   MUJOCO_GL=egl .venv/bin/python -m memorymaze_datagen.rollout.reasoning
    from ..config import RenderConfig, TrajectoryConfig

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    traj = TrajectoryConfig(size="15x15", n_forward=24, n_turn=0, n_return=16,
                            tour_policy="coverage", tour_temperature=0.5, tour_detour_prob=0.0)
    render = RenderConfig()
    render.show_borders = False
    render.show_targets = False
    render.visibility.enabled = True

    ep = rollout_reasoning_episode(1000, traj, render)
    assert ep["rgb"].shape[0] == 40, ep["rgb"].shape
    assert (ep["n_forward"], ep["n_turn"], ep["n_return"]) == (24, 0, 16)
    mask = ep["seen_mask"]
    # The prefix is its own reference set: every prefix pixel is SEEN or NO_GEOMETRY.
    assert not (mask[:24] == 0).any(), "a prefix pixel came back UNSEEN"
    frac = [float((mask[24:] == c).mean()) for c in (0, 1, 2)]
    print(f"continuation mask\tunseen={frac[0]:.3f}\tseen={frac[1]:.3f}\tno_geom={frac[2]:.3f}")
    print(f"prefix coverage\t{ep['forward_cell_coverage']}\tstuck\t{ep['stuck']['stuck']}")
    print("shapes\t" + "\t".join(f"{k}={np.shape(ep[k])}" for k in ("rgb", "depth", "seen_mask")))
