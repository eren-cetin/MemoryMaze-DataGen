"""Roll out one there-and-back episode with an exact N/K/M frame structure."""

import logging

import numpy as np

from ..control.motion import follow_for_frames, reverse_and_home, stop_then_spin
from ..env.maze_env import MazeEnv
from ..env.textures import cell_textures
from ..planning.grid import cell_coverage
from ..planning.route import plan_route
from ._common import EPISODE_PARAM_KEYS, _pad_segment, _params, raycast_depth, seen_masks
from .stuck import analyze_stuck

log = logging.getLogger(__name__)


def rollout_episode(seed, traj, render, verbose=True):
    """Roll out one there-and-back episode with an exact N/K/M frame structure.

    Plans a realistic target tour, walks it forward, turns around, and retraces
    it, capturing the egocentric RGB, per-frame pose, and a raycast metric depth
    map (in cells, ``inf`` = sky). The episode is always exactly
    ``n_forward + n_turn + n_return`` frames:
      1. forward leg -- N frames of walking;
      2. rotation -- K frames: brake to rest, then spin 180 degrees in place;
      3. reverse leg -- M frames retracing the forward path, walking on if frames remain.

    Args:
        seed: Maze/episode random seed.
        traj: Trajectory config -- the maze size, the N/K/M frame budget, the
            planner and the motion shaping (:class:`config.TrajectoryConfig`).
        render: Render config -- resolution, target border, camera and depth
            raycast (:class:`config.RenderConfig`).
        verbose: Print per-leg progress.

    Returns:
        A dict with ``rgb`` ``(T,R,R,3)`` uint8 and ``depth`` ``(T,R,R)`` float32
        at ``R = render.resolution``, ``agent_pos``/``agent_dir`` ``(T,2)``
        float32, ``maze_layout`` uint8, ``n_forward``/``n_turn``/``n_return``
        ints (T = their sum), ``padding`` dict, ``params`` dict, ``seed`` int,
        and ``stuck`` (the :func:`analyze_stuck` report over locomotion frames).
    """
    # A route needs enough cells to fill the forward frame budget; on a stuck
    # retry we lengthen it so the tour takes a different path around the snag.
    route_cells = max(30, traj.n_forward // 2)
    best = None
    for attempt in range(traj.max_stuck_retries + 1):
        ep = _rollout_once(seed, traj, render, route_cells, attempt)
        st = ep["stuck"]

        if verbose:
            last = "OK" if not st["stuck"] or attempt == traj.max_stuck_retries else "STUCK-retry"
            log.info(
                "seed %d: %d frames (N=%d K=%d M=%d), pad=%s, retrace err=%.2f, "
                "stuck=%s (stationary=%s), %s",
                seed,
                ep["rgb"].shape[0],
                ep["n_forward"],
                ep["n_turn"],
                ep["n_return"],
                ep["padding"],
                ep["_retrace_err"],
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

    ep = best[1]
    ep.pop("_retrace_err", None)
    return ep


def _rollout_once(seed, traj, render, route_cells, attempt):
    """Run one exact N/K/M rollout (see rollout_episode).

    Every argument is required: a forgotten one must be a TypeError here, not a
    silent fall back to a default that quietly renders the wrong dataset.
    """
    n_forward, n_turn, n_return = traj.n_forward, traj.n_turn, traj.n_return
    smooth_clearance = traj.smooth_clearance
    # Size the env's time limit to outlast the whole episode (memory_maze's 15x15 preset
    # stops at 4000 steps).
    env = MazeEnv(
        size=traj.size,
        seed=seed,
        render=render,
        min_steps=n_forward + n_turn + n_return,
    )
    obs = env.reset()
    start_pos, start_dir = obs["agent_pos"].copy(), obs["agent_dir"].copy()
    maze_layout = obs["maze_layout"].copy()  # constant for the episode
    # Unrecoverable once frames are stored, so capture it as a label (see env.textures).
    cell_tex, tex_names, tex_kinds, tex_rgb = cell_textures(env)

    # Per-seed RNG: reproducible route per seed, diverse across seeds. A stuck
    # re-roll (attempt > 0) mixes in the attempt to draw a genuinely different
    # route -- not just a longer one -- so the tour can route around a snag the
    # first path wedged on. The maze and start pose (from ``seed``) stay fixed.
    rng = np.random.default_rng(seed if attempt == 0 else [seed, attempt])
    # Shared with the UI's /api/procedural: a 'tour' (BFS + diagonal string-pull)
    # or 'spline_qp' (corridor-constrained cubic B-spline) forward route.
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

    # Forward leg -> exactly n_forward frames of continuous motion (the tour is
    # extended with new targets if it runs out, so the agent never idles).
    fwd_frames = [obs["image"].copy()]
    fwd_pos = [start_pos]
    fwd_dir = [start_dir]
    obs, f, p, d = follow_for_frames(
        env,
        obs,
        route,
        n_forward - 1,
        maze_layout,
        rng,
        traj,
        jitter=traj.waypoint_jitter,
        clearance=smooth_clearance,
    )
    fwd_frames += f
    fwd_pos += p
    fwd_dir += d
    pad_fwd = _pad_segment(fwd_frames, fwd_pos, fwd_dir, n_forward)

    # Rotation (K): brake to rest, then spin 180 degrees in place at a paced,
    # constant rate (no dither), reversing direction without translating.
    obs, tf, tp, td, n_brake = stop_then_spin(env, obs, n_turn, np.pi, steer_sign=traj.turn_sign)
    pad_turn = _pad_segment(tf, tp, td, n_turn)
    n_spin = n_turn - n_brake - pad_turn  # frames actually spent turning

    # Reverse (M): n_return frames retracing the walked forward positions (not a
    # re-smoothed route), then walking on.
    return_route = list(fwd_pos)[::-1]

    obs, rf, rp, rd, arrival = reverse_and_home(
        env, obs, return_route, n_return, traj, grid=maze_layout, rng=rng
    )

    pad_ret = _pad_segment(rf, rp, rd, n_return)
    end_pos_err = float(np.linalg.norm(np.asarray(rp[-1]) - start_pos)) if rp else 0.0
    retrace_err = min(
        (float(np.linalg.norm(np.asarray(q) - start_pos)) for q in rp), default=0.0
    )  # closest approach to start

    rgb = np.asarray(fwd_frames + tf + rf, dtype=np.uint8)
    agent_pos = np.asarray(fwd_pos + tp + rp, dtype=np.float32)
    agent_dir = np.asarray(fwd_dir + td + rd, dtype=np.float32)
    assert len(rgb) == n_forward + n_turn + n_return

    depth = raycast_depth(maze_layout, agent_pos, agent_dir, render)

    # Which pixels of the turn/reverse legs show maze the forward leg already saw.
    # Off by default: only the there-and-back structure gives it a meaning, and it
    # costs a reprojection pass over every (forward frame, later pixel) pair.
    seen_mask = (
        seen_masks(maze_layout, agent_pos, agent_dir, depth, render, n_forward)
        if render.visibility.enabled
        else None
    )

    # Stuck analysis over genuine locomotion only -- exclude the in-place
    # rotation block and any rare safety padding.
    active = np.ones(len(rgb), dtype=bool)
    active[n_forward : n_forward + n_turn] = False
    if pad_fwd:
        active[n_forward - pad_fwd : n_forward] = False
    if pad_ret:
        active[len(rgb) - pad_ret :] = False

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
        "n_forward": n_forward,
        "n_turn": n_turn,
        "n_return": n_return,
        "n_stop": n_brake,  # frames of the K-block spent braking to rest
        "n_spin": n_spin,  # frames of the K-block spent turning 180 deg
        "end_pos_err": round(end_pos_err, 3),  # |reverse-end - start| in cells
        # The reverse leg retraces the forward one, so this bounds what the
        # whole episode ever walked.
        "forward_cell_coverage": round(cell_coverage(maze_layout, fwd_pos), 3),
        "seed": int(seed),
        "params": _params(traj, render, EPISODE_PARAM_KEYS),
        "padding": {"forward": pad_fwd, "return": pad_ret},  # safety holds only (normally 0)
        "stuck": analyze_stuck(agent_pos, agent_dir, active=active),
        "_retrace_err": retrace_err,
    }
    # Absent rather than None when disabled: downstream keys off its presence, the
    # way the schema already keys off whether depth was stored.
    if seen_mask is not None:
        episode["seen_mask"] = seen_mask

    return episode
