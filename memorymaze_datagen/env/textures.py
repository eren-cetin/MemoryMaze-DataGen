"""Read back which texture the env assigned to every maze cell.

Wall colour is drawn from the env seed and is unrecoverable once frames are stored, so
recording it makes colour a ground-truth label. Grids come back in ``maze_layout``
orientation, so ``grid[1:-1, 1:-1]`` aligns with it and the outer ring is the border wall.
"""

from __future__ import annotations

import functools
import string

import numpy as np

_STYLE = "style_01"
_DEFAULT_FLOOR_CHAR = "."


@functools.lru_cache(maxsize=None)
def texture_rgb(name: str, floor: bool = False) -> tuple[int, ...]:
    """Mean RGB of a labmaze texture, for use as that cell's nominal colour."""
    import imageio.v2 as iio
    from labmaze import assets as labmaze_assets

    get = labmaze_assets.get_floor_texture_paths if floor else labmaze_assets.get_wall_texture_paths
    img = iio.imread(get(_STYLE)[name].format(name))[..., :3].reshape(-1, 3)
    return tuple(int(v) for v in img.mean(0))


def _grid(layer) -> np.ndarray:
    """A labmaze layer (newline-terminated string) as a 2-D char array."""
    return np.array([list(r) for r in str(layer).strip("\n").split("\n")])


def cell_textures(env) -> tuple[np.ndarray, list[str], list[str], list[tuple[int, int, int]]]:
    """Per-cell texture assignment for a built env.

    Args:
        env: A reset :class:`~env.maze_env.MazeEnv`.

    Returns:
        ``(grid, names, kinds, rgb)``; ``grid`` is ``(n+2, n+2)`` uint8 indexing the three
        parallel lists. ``kinds`` disambiguates the palettes, which share the name ``'blue'``.
    """
    arena = env._composer().task._maze_arena
    ent, var = _grid(arena._maze.entity_layer), _grid(arena._maze.variations_layer)

    wall_of = {c: t.name for c, t in arena._current_wall_texture.items()}
    floors = [t.name for t in arena._floor_textures]
    # Mirrors _make_floor_variations.
    rooms = floors[1:] or floors[:1]
    floor_of = {
        ch: (floors[0] if ch == _DEFAULT_FLOOR_CHAR else rooms[i % len(rooms)])
        for i, ch in enumerate(_DEFAULT_FLOOR_CHAR + string.ascii_uppercase)
    }

    names: list[str] = []
    kinds: list[str] = []
    rgb: list[tuple[int, int, int]] = []
    index: dict[tuple[str, bool], int] = {}

    def idx(name: str, is_floor: bool) -> int:
        key = (name, is_floor)
        if key not in index:
            index[key] = len(names)
            names.append(name)
            kinds.append("floor" if is_floor else "wall")
            rgb.append(texture_rgb(name, floor=is_floor))
        return index[key]

    out = np.zeros(ent.shape, dtype=np.uint8)
    for i in range(ent.shape[0]):
        for j in range(ent.shape[1]):
            c = ent[i, j]
            if c in wall_of:  # a wall char; spawn/target tokens and ' ' are floor
                out[i, j] = idx(wall_of[c], False)
            else:
                out[i, j] = idx(floor_of.get(var[i, j], floors[0]), True)

    # The entity layer is flipud of maze_layout (see entity_layer_from_maze_layout).
    return np.flipud(out).copy(), names, kinds, rgb
