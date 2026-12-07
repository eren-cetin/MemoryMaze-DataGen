"""Detect and classify where the agent stalls along a trajectory."""

import numpy as np

# Cap on how much of a leg boundary may be written off as the turnaround. A paced
# half-turn needs roughly ten frames; twice that is generous, and past it the agent is
# not turning around, it is wedged -- which is exactly what should still read as stuck.
MAX_TURNAROUND = 24


def turnaround_frames(agent_pos, agent_dir, start, move_eps=0.01, turn_eps=0.02,
                      max_frames=MAX_TURNAROUND) -> int:
    """Frames of on-the-spot turning at ``start``, i.e. the pivot into a return leg.

    An agent cannot walk backwards, so a hand-drawn return leg opens with the walker
    turning around where it stands. That is a stationary run long enough for
    :func:`analyze_stuck` to call it stuck, which it is not -- the same reason
    ``rollout_episode`` masks out its own rotation block. This measures how long the
    pivot lasts so the caller can mask exactly that and no more: it stops at the first
    frame that either translates or stops turning, so a genuine wedge (no turning) is
    zero-length here and stays counted.

    Args:
        agent_pos: ``(T, 2)`` per-frame position in cells.
        agent_dir: ``(T, 2)`` per-frame heading vector.
        start: Frame the return leg begins at.
        move_eps: Translation below which a step counts as stationary.
        turn_eps: Heading change above which a step counts as turning.
        max_frames: Hard cap, so a spin-out cannot be masked away entirely.

    Returns:
        The number of frames from ``start`` that are an in-place turn.
    """
    pos = np.asarray(agent_pos, dtype=float)
    dirs = np.asarray(agent_dir, dtype=float)
    n = 0
    for i in range(int(start), min(len(pos) - 1, int(start) + int(max_frames))):
        if np.linalg.norm(pos[i + 1] - pos[i]) >= move_eps:
            break

        a, b = dirs[i], dirs[i + 1]
        turn = abs(np.arctan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1]))
        if turn < turn_eps:
            break

        n += 1

    return n


def analyze_stuck(agent_pos, agent_dir, active=None, move_eps=0.01, turn_eps=0.02, long_run=8):
    """Detect and classify where the agent stops moving along a trajectory.

    A step is *stationary* when the agent barely translates (< ``move_eps``
    cells). Consecutive stationary steps form a run. A run is a **jam** (the
    agent wedged against geometry -- the failure we don't want) when it also
    barely turns; otherwise it is a **pivot** (an intentional in-place turn). A
    run is flagged ``stuck`` when it is a jam or runs longer than ``long_run``
    steps (an over-long stall, not a quick corner turn).

    Args:
        agent_pos: ``(T, 2)`` per-frame position in cells.
        agent_dir: ``(T, 2)`` per-frame heading vector.
        active: Optional ``(T,)`` bool mask of frames that are genuine
            locomotion (forward/reverse); steps touching an inactive frame are
            ignored, so the intentional rotation-idle and length padding are not
            counted as stuck.
        move_eps: Displacement (cells) below which a step counts as stationary.
        turn_eps: Per-step heading change (rad) below which a stationary run is
            treated as not turning (a jam rather than a pivot).
        long_run: Stationary-run length above which it is flagged stuck.

    Returns:
        A JSON-serializable dict: ``n_frames``, ``stationary_frac``,
        ``jam_frac``, ``n_stuck_runs``, ``max_stuck_run``, ``stuck`` (bool), and
        ``runs`` (each ``{start, length, total_turn_rad, kind, stuck}``).
    """
    pos = np.asarray(agent_pos, dtype=float)
    dirn = np.asarray(agent_dir, dtype=float)
    disp = np.linalg.norm(np.diff(pos, axis=0), axis=1)  # (T-1,)
    ang = np.arctan2(dirn[:, 1], dirn[:, 0])
    turn = np.abs((np.diff(ang) + np.pi) % (2 * np.pi) - np.pi)  # (T-1,)
    stationary = disp < move_eps
    if active is not None:
        active = np.asarray(active, dtype=bool)
        stationary = stationary & active[:-1] & active[1:]  # only within locomotion

    runs, i, n = [], 0, len(stationary)
    while i < n:
        if not stationary[i]:
            i += 1
            continue

        j = i
        while j < n and stationary[j]:
            j += 1

        length = j - i
        total_turn = float(turn[i:j].sum())
        kind = "jam" if total_turn < turn_eps * length else "pivot"
        runs.append(
            {
                "start": int(i),
                "length": int(length),
                "total_turn_rad": round(total_turn, 4),
                "kind": kind,
                "stuck": kind == "jam" or length > long_run,
            }
        )
        i = j

    stuck_runs = [r for r in runs if r["stuck"]]
    jam_steps = sum(r["length"] for r in runs if r["kind"] == "jam")
    # Fractions are over the locomotion steps considered (active steps if masked).
    denom = int((active[:-1] & active[1:]).sum()) if active is not None else n
    denom = max(denom, 1)
    return {
        "n_frames": int(pos.shape[0]),
        "stationary_frac": round(sum(r["length"] for r in runs) / denom, 4),
        "jam_frac": round(jam_steps / denom, 4),
        "n_stuck_runs": len(stuck_runs),
        "max_stuck_run": max((r["length"] for r in stuck_runs), default=0),
        "stuck": bool(stuck_runs),
        "runs": runs,
    }
