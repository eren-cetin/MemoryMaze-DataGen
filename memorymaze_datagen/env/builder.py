"""Resolve a maze-size string to a memory_maze env builder.

memory_maze ships presets for 9x9/11x11/13x13/15x15 only; any other odd square is
built from the same ``tasks._memory_maze`` at the 15x15 room density.
"""

import functools
import math

from ._bootstrap import maze_mod, tasks
from .patches import share_arena_materials

# memory_maze runs its control loop at this rate, and _memory_maze turns a time limit in
# seconds into exactly ``time_limit * control_freq`` env steps.
_CONTROL_FREQ = 4.0

# Preset time limits, mirrored from memory_maze.tasks. A longer rollout rebuilds the
# preset with only the limit raised; ``time_limit`` never touches the arena RNG, so the
# seed keeps its maze, targets and spawn pose.
_PRESETS = {  # size -> (n_targets, time_limit_seconds, extra _memory_maze kwargs)
    "9x9": (3, 250, {}),
    "11x11": (4, 500, {}),
    "13x13": (5, 750, {}),
    "15x15": (6, 1000, {"max_rooms": 9, "room_max_size": 3}),
}


def _limit_seconds(min_steps):
    """Time limit in seconds whose ``time_limit * control_freq`` budget covers ``min_steps``."""
    return math.ceil(min_steps / _CONTROL_FREQ)


# memory_maze only defines presets for 9x9/11x11/13x13/15x15, but the
# tasks._memory_maze it wraps takes the inner size as a plain int. Bigger mazes
# keep the 15x15 room density (9 rooms per 225 inner cells), so a larger maze
# looks like a 15x15 that simply carries on further.
_ROOMS_PER_CELL = 9 / 15**2

# Targets scale with the maze's side, not its area: they are only tour subgoals
# (the spheres are buried), and each one adds per-frame work.
_TARGETS_PER_SIDE = 6 / 15

def _extend_target_palette(n_targets):
    """Grow memory_maze's 6-colour target palette to cover ``n_targets``.

    ``MemoryMazeTask._create_targets`` indexes ``TARGET_COLORS`` directly, so a
    maze wanting more targets than colours dies with an IndexError. The colours
    are never seen here -- :func:`hide_target_objects` buries the spheres and the
    rollout only reads their xy positions as tour subgoals -- so cycling the six
    base colours is enough, and keeps the palette deterministic.
    """
    base = getattr(maze_mod, "_BASE_TARGET_COLORS", None)
    if base is None:
        base = list(maze_mod.TARGET_COLORS)
        maze_mod._BASE_TARGET_COLORS = base

    if n_targets > len(maze_mod.TARGET_COLORS):
        reps = -(-n_targets // len(base))  # ceil
        maze_mod.TARGET_COLORS = (base * reps)[:n_targets]


def builder_for(size, min_steps=0):
    """Return the env builder for ``size`` (e.g. ``'15x15'``, ``'81x81'``).

    Uses memory_maze's own preset when it has one, so 9x9/11x11/13x13/15x15 keep
    their exact published parameters, and otherwise builds the size from
    ``tasks._memory_maze`` at the 15x15 room/target density.

    Args:
        size: ``'<n>x<n>'`` inner maze size. ``n`` must be odd -- labmaze builds
            the outer grid as ``n + 2`` and rejects even dimensions.
        min_steps: Env steps the caller's rollout will take. A preset whose
            published time limit cannot cover them is rebuilt with its own maze
            parameters and a limit that can, so the episode cannot end mid-leg.
            The default of 0 keeps the published preset unconditionally.

    Returns:
        A callable taking ``global_observables`` / ``seed`` keyword arguments.

    Raises:
        ValueError: If ``size`` is malformed, non-square, or even.
    """
    builder = getattr(tasks, f"memory_maze_{size}", None)
    if builder is not None:
        preset = _PRESETS.get(size)
        if preset is None or min_steps <= preset[1] * _CONTROL_FREQ:
            return builder

        # Same maze parameters the preset passes, with only the limit raised.
        n_targets, _, extra = preset
        return functools.partial(
            tasks._memory_maze,
            int(size.split("x")[0]),
            n_targets,
            _limit_seconds(min_steps),
            **extra,
        )

    try:
        rows, cols = (int(v) for v in size.split("x"))
    except ValueError:
        raise ValueError(f"maze size must look like '21x21'; got {size!r}") from None

    if rows != cols:
        raise ValueError(f"maze size must be square; got {size!r}")

    if rows < 5 or rows % 2 == 0:
        raise ValueError(f"maze size must be an odd number of cells >= 5; got {size!r}")

    n_targets = max(1, round(_TARGETS_PER_SIDE * rows))
    _extend_target_palette(n_targets)
    share_arena_materials()

    return functools.partial(
        tasks._memory_maze,
        rows,
        n_targets,
        # Episode time limit in seconds at 4 Hz control. Scaled with area so a
        # big maze cannot time out mid-rollout, and never below what the caller's
        # rollout actually needs.
        max(4 * rows * cols, _limit_seconds(min_steps)),
        max_rooms=max(1, round(_ROOMS_PER_CELL * rows * cols)),
        room_max_size=3,  # the 15x15 preset's value, so corridors stay tight
    )
