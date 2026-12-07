"""Low-level motion primitives: paced spin, waypoint following, retrace-home."""

import numpy as np

from ..planning.grid import cell_of, plan_path, smooth_route, waypoint_in_cell
from .steering import choose_action, heading_angle, wrap

# Wedge detection and escape.
STALL_EPS = 0.008  # per-frame displacement below which a commanded advance counts as stalled
STALL_PATIENCE = 6  # stalled frames before the escape fires
ESCAPE_FRAMES = 6  # frames spent backing off and reorienting
ESCAPE_REVERSE = -0.5  # reverse throttle during the escape
ESCAPE_TURN = 0.6  # turn magnitude during the escape


def stop_then_spin(
    env, obs, n_frames, total_angle, steer_sign=+1, move_eps=0.01, omega_full=0.32
):
    """Halt, then smoothly spin in place -- the forward->reverse state change.

    Over exactly ``n_frames``: brake (noop) until the agent is at rest, then
    rotate ``total_angle`` in place over the remaining frames at a paced rate
    that lands exactly on ``total_angle`` on the final frame (no bang-bang dither).

    Args:
        env: The MazeEnv to drive.
        obs: Current observation dict (the agent's present state).
        n_frames: Exact number of frames the stop + spin should span.
        total_angle: Rotation to perform (radians); ``pi`` for a 180-degree flip.
        steer_sign: Left/right turn convention (+1 for this env).
        move_eps: Displacement (cells) below which the agent counts as at rest.
        omega_full: measured rad/frame at full turn (steer=1), used to size the
            paced command. The per-frame remaining/frames feedback corrects any
            inaccuracy so the rotation still lands on ``total_angle``.

    Returns:
        ``(obs, frames, positions, directions, n_brake)`` -- ``n_brake`` frames
        of braking (the stop); the rest is the smooth spin.
    """
    frames, positions, directions = [], [], []
    prev = obs["agent_pos"].copy()
    n_brake, braking, cum = 0, True, 0.0
    prev_h = heading_angle(obs["agent_dir"])
    while len(frames) < n_frames:
        if braking:
            obs, done = env.step(0)  # noop -> coast to rest
            moved = np.linalg.norm(obs["agent_pos"] - prev)
            prev = obs["agent_pos"].copy()
            n_brake += 1
            if moved < move_eps:  # at rest -> spin from the next frame
                braking = False
                prev_h = heading_angle(obs["agent_dir"])
        else:
            spin_left = n_frames - len(frames)  # frames incl. this one
            omega = max((total_angle - cum) / spin_left, 0.0)  # rad to cover this frame
            turn = float(np.clip(omega / omega_full, 0.0, 1.0)) * steer_sign
            obs, done = env.step_continuous([0.0, turn])
            h = heading_angle(obs["agent_dir"])
            cum += abs(wrap(h - prev_h))
            prev_h = h

        frames.append(obs["image"].copy())
        positions.append(obs["agent_pos"].copy())
        directions.append(obs["agent_dir"].copy())
        if done:
            break

    return obs, frames, positions, directions, n_brake


def _extend_route(route, grid, rng, clearance, jitter):
    """Append a corridor path from the route's end to a random open cell.

    Lets a leg keep walking (never idle) when it would otherwise run out of
    waypoints -- e.g. the reverse retrace reaching the start before its frame
    budget is spent.
    """
    cur = cell_of(route[-1])
    open_cells = [(r, c) for r in range(grid.shape[0]) for c in range(grid.shape[1]) if grid[r, c]]
    for _ in range(20):
        dest = tuple(open_cells[rng.integers(len(open_cells))])
        path = plan_path(grid, cur, dest, rng)
        if path is not None and len(path) > 3:
            ext = [waypoint_in_cell(c, grid, rng, jitter) for c in path[1:]]
            if clearance is not None:
                ext = smooth_route([route[-1]] + ext, grid, clearance)[1:]
            return route + ext

    return route


def _open_side(pos, dir_vec, grid, probe=0.7):
    """Return which side of the heading is open floor: +1 left, -1 right, 0 tie.

    Probes one floor cell to the left and right of the current heading; used to
    steer a wedged agent off a wall toward clear space (not toward the corner it
    is caught on).
    """
    hx, hy = float(dir_vec[0]), float(dir_vec[1])
    n = (hx * hx + hy * hy) ** 0.5 or 1.0
    lx, ly = -hy / n, hx / n  # unit left (CCW 90 deg) of the heading

    def floor_at(px, py):
        c, r = int(px), int(py)  # agent (x, y) indexes grid[row=y, col=x]
        if 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]:
            return grid[r, c] != 0
        return False

    left = floor_at(pos[0] + probe * lx, pos[1] + probe * ly)
    right = floor_at(pos[0] - probe * lx, pos[1] - probe * ly)
    if left and not right:
        return +1
    if right and not left:
        return -1
    return 0


def _unwedge(env, obs, frames, positions, directions, n_frames, grid,
             turn_sign, escape_frames, reverse, turn_mag):
    """Back off a wall and turn toward open space, a human-like bump-and-correct.

    Drives a short burst of continuous ``[reverse, turn]`` -- unloading the wall
    contact and reorienting toward the open side -- so the agent pops off the
    corner and can re-approach its waypoint on the same planned route. Appends
    the recovery frames (they count toward ``n_frames``) and returns
    ``(obs, n_added)``.
    """
    added = 0
    for _ in range(escape_frames):
        if len(frames) >= n_frames:
            break

        turn = _open_side(obs["agent_pos"], obs["agent_dir"], grid) * turn_mag * turn_sign
        obs, done = env.step_continuous([reverse, turn])
        frames.append(obs["image"].copy())
        positions.append(obs["agent_pos"].copy())
        directions.append(obs["agent_dir"].copy())
        added += 1
        if done:
            break

    return obs, added


def follow_for_frames(
    env, obs, route, n_frames, grid, rng, traj, jitter, clearance,
    start_idx=1, stop_at_end=False,
):
    """Walk up to ``n_frames`` along ``route``, always moving.

    Steers toward each waypoint, switching to the next within ``advance_radius``.
    When the route runs out it is extended with a fresh reachable target, so the
    segment is filled with motion. With ``traj.unwedge`` a wall-wedge (no
    translation for ``STALL_PATIENCE`` frames) triggers :func:`_unwedge`.

    Args:
        env: The MazeEnv to drive.
        obs: Current observation dict.
        route: Waypoints ``(K, 2)`` in cells.
        n_frames: Maximum number of frames to walk.
        grid: Maze layout, used to extend the route and to unwedge.
        rng: Random generator for route extension.
        traj: Trajectory config (steering knobs).
        jitter: Waypoint jitter for route extension.
        clearance: Smoothing clearance for route extension.
        start_idx: Index of the first waypoint to steer toward.
        stop_at_end: Finish at the last waypoint instead of extending the route;
            ``n_frames`` is then only a safety cap (hand-drawn paths).

    Returns:
        ``(obs, frames, positions, directions)`` for the frames walked.
    """
    advance_radius = traj.advance_radius
    turn_thresh = traj.turn_thresh
    turn_sign = traj.turn_sign
    budget = traj.waypoint_budget
    unwedge = traj.unwedge

    frames, positions, directions = [], [], []
    route = list(route)
    wp_idx = start_idx
    steps_on_wp = 0
    stall = 0
    prev = obs["agent_pos"].copy()
    while len(frames) < n_frames:
        if stop_at_end:
            if wp_idx >= len(route):
                break  # reached the final drawn waypoint
        elif wp_idx >= len(route) - 1:
            route = _extend_route(route, grid, rng, clearance, jitter)
            if wp_idx >= len(route) - 1:
                break  # degenerate maze: nowhere left to walk

        target = route[wp_idx]
        if np.linalg.norm(target - obs["agent_pos"]) < advance_radius or steps_on_wp >= budget:
            wp_idx += 1
            steps_on_wp = 0
            stall = 0
            continue

        a = choose_action(
            obs["agent_pos"], obs["agent_dir"], target, turn_thresh=turn_thresh, turn_sign=turn_sign
        )
        obs, done = env.step(a)
        moved = np.linalg.norm(obs["agent_pos"] - prev)
        prev = obs["agent_pos"].copy()
        frames.append(obs["image"].copy())
        positions.append(obs["agent_pos"].copy())
        directions.append(obs["agent_dir"].copy())
        steps_on_wp += 1
        if done:
            break

        # Wedge = commanded forward (1/4/5) but barely moving; turns (2/3) reset it.
        stall = stall + 1 if (a in (1, 4, 5) and moved < STALL_EPS) else 0
        if unwedge and stall >= STALL_PATIENCE and len(frames) < n_frames:
            obs, added = _unwedge(
                env, obs, frames, positions, directions, n_frames, grid,
                turn_sign=turn_sign, escape_frames=ESCAPE_FRAMES,
                reverse=ESCAPE_REVERSE, turn_mag=ESCAPE_TURN,
            )
            steps_on_wp += added  # persistent wedges hit the budget and skip the waypoint
            stall = 0
            prev = obs["agent_pos"].copy()

    return obs, frames, positions, directions


def reverse_and_home(env, obs, path, n_frames, traj, grid=None, rng=None):
    """Retrace ``path`` back to the start, then keep walking to fill the frames.

    Once the start is reached the route is extended to a fresh reachable target,
    so the whole leg is continuous motion. Applies the same :func:`_unwedge`
    recovery as the forward leg.

    Args:
        env: The MazeEnv to drive.
        obs: Current observation dict.
        path: Waypoints ending at the forward start.
        n_frames: Number of frames to walk.
        traj: Trajectory config (steering knobs).
        grid: Maze layout; needed for route extension and unwedging.
        rng: Random generator for route extension; without it the walk stops
            when the path runs out.

    Returns:
        ``(obs, frames, positions, directions, arrival_frame)``, where
        ``arrival_frame`` is the frame at which the start was first reached
        (``n_frames`` if never).
    """
    advance_radius = traj.advance_radius
    turn_thresh = traj.turn_thresh
    turn_sign = traj.turn_sign
    budget = traj.waypoint_budget
    unwedge = traj.unwedge
    capture_radius = traj.capture_radius
    jitter = traj.waypoint_jitter
    clearance = traj.smooth_clearance

    frames, positions, directions = [], [], []
    path = list(path)
    n_wp = len(path)
    orig_end = np.asarray(path[-1])  # the forward start (before any extension)
    wp_idx, steps_on_wp, arrival = 1, 0, n_frames
    stall = 0
    prev = obs["agent_pos"].copy()
    while len(frames) < n_frames:
        pos = obs["agent_pos"]
        # First return to the start -- the there-and-back point (metadata only).
        if (
            arrival == n_frames
            and wp_idx >= n_wp - 1
            and np.linalg.norm(orig_end - pos) < capture_radius
        ):
            arrival = len(frames)

        # Out of waypoints -> extend so the agent keeps moving instead of idling.
        if wp_idx >= len(path) - 1:
            if rng is not None:
                path = _extend_route(path, grid, rng, clearance, jitter)
            if wp_idx >= len(path) - 1:
                break  # can't extend (degenerate maze): stop rather than spin

        target = path[wp_idx]
        if np.linalg.norm(target - pos) < advance_radius or steps_on_wp >= budget:
            wp_idx += 1
            steps_on_wp = 0
            stall = 0
            continue

        a = choose_action(
            pos, obs["agent_dir"], target, turn_thresh=turn_thresh, turn_sign=turn_sign
        )
        obs, done = env.step(a)
        moved = np.linalg.norm(obs["agent_pos"] - prev)
        prev = obs["agent_pos"].copy()
        frames.append(obs["image"].copy())
        positions.append(obs["agent_pos"].copy())
        directions.append(obs["agent_dir"].copy())
        steps_on_wp += 1
        if done:
            break

        stall = stall + 1 if (a in (1, 4, 5) and moved < STALL_EPS) else 0
        if unwedge and grid is not None and stall >= STALL_PATIENCE and len(frames) < n_frames:
            obs, added = _unwedge(
                env, obs, frames, positions, directions, n_frames, grid,
                turn_sign=turn_sign, escape_frames=ESCAPE_FRAMES,
                reverse=ESCAPE_REVERSE, turn_mag=ESCAPE_TURN,
            )
            steps_on_wp += added
            stall = 0
            prev = obs["agent_pos"].copy()

    return obs, frames, positions, directions, arrival
