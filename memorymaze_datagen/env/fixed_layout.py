"""Build an env whose maze is a stored ``maze_layout`` grid rather than a seed.

The released episodes record their layout but not the seed, so they cannot be
reproduced with ``MazeEnv(size, seed=...)``.

Wall/floor occupancy round-trips exactly, which is all the wall geoms need. The
``variations_layer`` (the floor rooms) is rebuilt from the layout geometry -- see
:func:`variations_layer_from_entity`. The wall-texture assignment still does not
round-trip: it follows the env seed, so pass a per-episode one.
"""

from __future__ import annotations

import contextlib
import functools

import labmaze
import numpy as np

from ._bootstrap import maze_mod
from .blocks import block_chars_for, nblocks_for

WALL, FLOOR = "*", " "

# labmaze's floor alphabet: '.' = default floor, A-Z = rooms (all one texture, so only
# membership matters).
_DEFAULT_FLOOR_CHAR = "."
_ROOM_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_ROOM = 3  # corridors are one cell wide, so a 3x3 all-floor block is exactly a room


def entity_layer_from_maze_layout(maze_layout) -> str:
    """Rebuild labmaze's entity layer from a stored ``maze_layout`` grid.

    Inverts ``MazeLayoutWrapper``: drop the outer ring, flip vertically, mark
    ``' '``/``'P'``/``'G'`` as 1. The fixed maze redraws spawn/target tokens itself.

    Args:
        maze_layout: ``(n, n)`` grid, 1 = floor, 0 = wall (the inner cells only).

    Returns:
        The ``(n+2, n+2)`` entity layer, walls carrying their per-block char.
        ``labmaze.TextGrid`` requires the trailing newline.
    """
    inner = np.flipud(np.asarray(maze_layout))
    n = inner.shape[0] + 2  # the enclosing wall ring is outside the observable
    grid = np.full((n, n), WALL, dtype="<U1")
    grid[1:-1, 1:-1] = np.where(inner == 1, FLOOR, WALL)

    # Without this every wall shares one char and the maze renders in a single colour.
    # Must match memory_maze's own tiling exactly -- see env.blocks.
    nb, chars = nblocks_for(n), block_chars_for(n)
    ivar = 0
    for i in range(nb):
        for j in range(nb):
            block = grid[i * n // nb : (i + 1) * n // nb, j * n // nb : (j + 1) * n // nb]
            block[block == WALL] = chars[ivar]  # a view, so this writes through
            ivar += 1

    return "\n".join("".join(row) for row in grid) + "\n"


def variations_layer_from_entity(entity_layer: str) -> str:
    """Rebuild labmaze's floor-variation layer from the entity layer's geometry.

    Corridors are one cell wide, so cells covered by a 3x3 all-floor block are exactly the room
    cells. Without it the layer is all-``'.'`` and the floor renders uniform.

    Args:
        entity_layer: From :func:`entity_layer_from_maze_layout`.

    Returns:
        The variations layer, one char per cell, newline-terminated for ``labmaze``.
    """
    grid = np.array([list(r) for r in entity_layer.strip("\n").split("\n")])
    floor = grid == FLOOR
    h, w = floor.shape

    room = np.zeros_like(floor)
    for i in range(h - _ROOM + 1):
        for j in range(w - _ROOM + 1):
            if floor[i : i + _ROOM, j : j + _ROOM].all():
                room[i : i + _ROOM, j : j + _ROOM] = True

    # One char per connected room, as the generator does; appearance is unaffected.
    out = np.full(grid.shape, _DEFAULT_FLOOR_CHAR, dtype="<U1")
    seen = np.zeros_like(room)
    n = 0
    for start in map(tuple, np.argwhere(room)):
        if seen[start]:
            continue

        char = _ROOM_CHARS[n % len(_ROOM_CHARS)]
        n += 1
        stack = [start]
        seen[start] = True
        while stack:
            i, j = stack.pop()
            out[i, j] = char
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = i + di, j + dj
                if 0 <= a < h and 0 <= b < w and room[a, b] and not seen[a, b]:
                    seen[a, b] = True
                    stack.append((a, b))

    return "\n".join("".join(r) for r in out) + "\n"


@contextlib.contextmanager
def use_fixed_layout(entity_layer: str, n_targets: int = 6, variations_layer: str | None = None):
    """Make every env built inside the block use ``entity_layer``.

    Wraps ``_build`` rather than replacing it, so other patches in the chain still
    apply. Safe because ``_build`` only reads the maze's width/height.

    Args:
        entity_layer: From :func:`entity_layer_from_maze_layout`.
        n_targets: Targets the arena must place; too few and ``_place_targets``
            retries ``regenerate`` forever.
        variations_layer: Floor rooms; ``None`` derives them from ``entity_layer``
            (:func:`variations_layer_from_entity`), which is what re-rendering wants.
    """
    if variations_layer is None:
        variations_layer = variations_layer_from_entity(entity_layer)

    arena_cls = maze_mod.MazeWithTargetsArena
    stock_build = arena_cls._build

    @functools.wraps(stock_build)
    def build_with_fixed_maze(self, *args, **kwargs):
        stock_build(self, *args, **kwargs)
        self._maze = labmaze.FixedMazeWithRandomGoals(
            entity_layer=entity_layer,
            variations_layer=variations_layer,
            num_spawns=1,
            num_objects=max(1, int(n_targets)),
            # Its own stream: drawing the spawn/target cells from the env's RandomState
            # would shift the wall-texture picks that come after.
            random_state=np.random.RandomState(0),
        )

    arena_cls._build = build_with_fixed_maze
    try:
        yield
    finally:
        arena_cls._build = stock_build
