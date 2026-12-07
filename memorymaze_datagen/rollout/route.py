"""Roll out an episode along caller-supplied waypoint paths (forward, optional return)."""

import logging

import numpy as np

from ..control.motion import follow_for_frames
from ..env.maze_env import MazeEnv
from ..env.textures import cell_textures
from ..planning.grid import cell_coverage, round_route
from ._common import ROUTE_PARAM_KEYS, _params, raycast_depth
from .stuck import analyze_stuck, turnaround_frames

log = logging.getLogger(__name__)


def rollout_route(seed, waypoints, traj, render, max_frames=1500, target_frames=None,
                  back_waypoints=None, verbose=True):
    """Roll out an episode that follows one or two hand-drawn waypoint paths.

    Unlike :func:`rollout_episode` (which plans its own there-and-back tour), this
    drives the agent along a caller-supplied list of ``(x, y)`` waypoints in cell
    coordinates -- the path a user drew on the maze layout in the UI. By default it
    stops once the last waypoint is reached; with ``target_frames`` set it instead
    produces exactly that many frames, extending the route with fresh reachable
    targets if the path runs out (used for procedural tours of a chosen length).

    With ``back_waypoints`` the agent then walks a return leg that continues from
    the forward leg's final pose in the same env (no reset, which would regenerate
    the maze). It turns around while walking, so ``n_turn`` stays 0. The drawn shape
    is followed as-is; junction rounding only applies when ``smooth_clearance`` is set.

    Args:
        seed: Maze/spawn random seed (same env as :func:`rollout_episode`).
        waypoints: Ordered ``(x, y)`` points in cell units (x = column, y = row),
            as drawn on the layout. Assumed to lie on open floor.
        traj: Trajectory config; the maze size and motion shaping. Note that
            ``traj.smooth_clearance`` is what enables junction rounding here --
            the UI leaves it None so a drawn stroke keeps its corners.
        render: Render config -- resolution, target border, camera and depth.
        max_frames: Safety cap on total episode length (``target_frames`` unset); the
            walk normally ends earlier, when it reaches the final waypoint. The return
            leg gets whatever the forward leg left of the budget.
        target_frames: If set, produce exactly this many frames -- the walk keeps
            going (extending the route) rather than stopping at the last waypoint.
            Sizes the forward leg only; a return leg always stops at its last waypoint.
        back_waypoints: Ordered ``(x, y)`` points for the return leg, or None for a
            forward-only episode (byte-identical to omitting it). Anchored on the
            forward leg's final position, so the first point continues from there --
            the same role the spawn plays for ``waypoints``.
        verbose: Log a one-line summary.

    Returns:
        The same episode dict as :func:`rollout_episode` (``rgb``, ``depth``,
        ``agent_pos``/``agent_dir``, ``maze_layout``, ``cell_texture`` and its
        ``texture_*`` lists, ``forward_cell_coverage``, ``n_forward``/``n_turn``/
        ``n_return``, ``seed``, ``params``, ``stuck``), with ``n_turn``/``n_stop``/
        ``n_spin`` always 0 and ``n_return`` 0 unless a return leg was drawn. It never
        carries ``seen_mask``.
    """
    env = MazeEnv(size=traj.size, seed=seed, render=render)
    obs = env.reset()
    start_pos, start_dir = obs["agent_pos"].copy(), obs["agent_dir"].copy()
    maze_layout = obs["maze_layout"].copy()
    # Unrecoverable once frames are stored, so capture it as a label (see env.textures).
    cell_tex, tex_names, tex_kinds, tex_rgb = cell_textures(env)
    rng = np.random.default_rng(seed)
    smooth_clearance = traj.smooth_clearance

    # Prepend the true spawn so the agent starts where the env actually placed it,
    # regardless of where the stroke began.
    route = [start_pos.astype(float)] + [np.asarray(w, dtype=float) for w in waypoints]
    if smooth_clearance is not None and traj.round_iters:
        route = round_route(route, maze_layout, smooth_clearance, iters=traj.round_iters)

    frames = [obs["image"].copy()]
    fwd_pos = [start_pos]
    fwd_dir = [start_dir]
    # target_frames -> walk exactly N frames (the initial frame + N-1 stepped, as
    # rollout_episode's forward leg counts), extending the route past its end;
    # otherwise stop at the last waypoint.
    if target_frames is not None:
        obs, f, p, d = follow_for_frames(
            env,
            obs,
            route,
            max(0, int(target_frames) - 1),
            maze_layout,
            rng,
            traj,
            jitter=0.0,
            clearance=smooth_clearance,
            stop_at_end=False,
        )
    else:
        obs, f, p, d = follow_for_frames(
            env,
            obs,
            route,
            max_frames,
            maze_layout,
            rng,
            traj,
            jitter=0.0,
            clearance=smooth_clearance,
            stop_at_end=True,
        )
    frames += f
    fwd_pos += p
    fwd_dir += d
    n_forward = len(frames)

    bwd_frames, bwd_pos, bwd_dir = [], [], []
    if back_waypoints:
        # Continue from the forward leg's final pose, the role the spawn plays for the
        # forward stroke.
        back_route = [np.asarray(obs["agent_pos"], dtype=float)]
        back_route += [np.asarray(w, dtype=float) for w in back_waypoints]
        if smooth_clearance is not None and traj.round_iters:
            back_route = round_route(back_route, maze_layout, smooth_clearance,
                                     iters=traj.round_iters)

        obs, bwd_frames, bwd_pos, bwd_dir = follow_for_frames(
            env,
            obs,
            back_route,
            max(0, int(max_frames) - n_forward),  # max_frames caps the whole episode
            maze_layout,
            rng,
            traj,
            jitter=0.0,
            clearance=smooth_clearance,
            stop_at_end=True,
        )
        if not bwd_frames:
            log.warning("seed %d: the return stroke produced no frames (every waypoint "
                        "within advance_radius of the forward leg's end?)", seed)

    n_return = len(bwd_frames)
    rgb = np.asarray(frames + bwd_frames, dtype=np.uint8)
    agent_pos = np.asarray(fwd_pos + bwd_pos, dtype=np.float32)
    agent_dir = np.asarray(fwd_dir + bwd_dir, dtype=np.float32)
    depth = raycast_depth(maze_layout, agent_pos, agent_dir, render)
    # The agent has to pivot on the spot to set off back down the corridor, and a paced
    # half-turn outlasts analyze_stuck's stationary-run threshold. Mask it out the way
    # rollout_episode masks its own rotation block, or every there-and-back would report
    # itself stuck.
    active = np.ones(len(rgb), dtype=bool)
    if n_return:
        active[n_forward : n_forward + turnaround_frames(agent_pos, agent_dir, n_forward)] = False

    stuck = analyze_stuck(agent_pos, agent_dir, active=active)

    if verbose:
        log.info(
            "route seed %d: %d frames (N=%d M=%d) from %d+%d waypoints, "
            "stuck=%s (stationary=%s)",
            seed,
            len(rgb),
            n_forward,
            n_return,
            len(waypoints),
            len(back_waypoints or ()),
            stuck["stuck"],
            stuck["stationary_frac"],
        )

    return {
        "rgb": rgb,
        "depth": depth,
        "agent_pos": agent_pos,
        "agent_dir": agent_dir,
        "maze_layout": maze_layout.astype(np.uint8),
        "cell_texture": cell_tex,
        "texture_names": tex_names,
        "texture_kinds": tex_kinds,
        "texture_rgb": tex_rgb,
        # Forward leg only: it bounds what a retrieval model could have seen, so the
        # return leg must not inflate it.
        "forward_cell_coverage": round(cell_coverage(maze_layout, fwd_pos), 3),
        "n_forward": n_forward,
        # No turn leg: the agent pivots while walking the first return waypoints rather
        # than in a separate budgeted block, so there is nothing to label.
        "n_turn": 0,
        "n_return": n_return,
        "n_stop": 0,
        "n_spin": 0,
        "seed": int(seed),
        "params": _params(traj, render, ROUTE_PARAM_KEYS, n_waypoints=len(waypoints),
                          n_back_waypoints=len(back_waypoints or ())),
        "padding": {"forward": 0, "return": 0},
        "stuck": stuck,
    }
