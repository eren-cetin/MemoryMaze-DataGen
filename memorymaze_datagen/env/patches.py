"""Monkeypatches applied to memory_maze / dm_control before an env is built.

Each installer is idempotent and guarded by a flag on the patched class, because
the maze model is recompiled on every reset.
"""

import functools
import string

import numpy as np

from ._bootstrap import _covering, _labmaze_textures, _mazes, _target_sphere, maze_mod
from .blocks import block_chars_for, nblocks_for, wall_chars_for

# The texture style memory_maze registers for every wall char (memory_maze's tasks.py).
_WALL_STYLE = "style_01"

# dm_control refuses a camera larger than MuJoCo's offscreen buffer (640x480 by
# default), so past 480px the buffer must be grown on the arena model first.
_MUJOCO_OFFSCREEN_DEFAULT = 480
_offscreen_px = 0

# Largest inner size whose arena stays under MuJoCo's 999-material render cap
# (one material per floor tile and three per wall block). Above it the arena
# shares materials (see share_arena_materials).
MAX_PER_TILE_MATERIAL_SIZE = 31


def hide_target_objects():
    """Sink the maze's target spheres far below the floor so they never render.

    The spheres only drive the task reward, which this rollout ignores; path
    planning reads only their xy, which the z shift leaves intact. Also drops
    ``TargetSphere.after_substep``, a per-substep contact scan that can never
    fire once the spheres are buried (and the dominant per-frame cost).

    Patches ``TargetSphere._build`` so the shift is reapplied on every model
    compile, including each reset. Calling this more than once is a no-op.
    """
    if getattr(_target_sphere.TargetSphere, "_objects_hidden", False):
        return

    original_build = _target_sphere.TargetSphere._build

    def buried_build(self, *args, **kwargs):
        original_build(self, *args, **kwargs)
        self._geom.pos = [0.0, 0.0, -50.0]  # well below the floor plane

    def no_touch_check(self, physics, unused_random_state):
        """Buried targets cannot be contacted, so skip the contact rescan."""

    _target_sphere.TargetSphere._build = buried_build
    _target_sphere.TargetSphere.after_substep = no_touch_check
    _target_sphere.TargetSphere._objects_hidden = True


def ensure_offscreen_framebuffer(resolution):
    """Grow the arena's offscreen framebuffer to fit a ``resolution`` px camera.

    Patches ``_build`` because the size is validated at physics-compile time. The
    buffer only ever grows, so mixing resolutions in one process keeps working.
    """
    global _offscreen_px
    if resolution <= _MUJOCO_OFFSCREEN_DEFAULT and _offscreen_px == 0:
        return

    _offscreen_px = max(_offscreen_px, int(resolution), _MUJOCO_OFFSCREEN_DEFAULT)
    if getattr(maze_mod.MazeWithTargetsArena, "_framebuffer_patched", False):
        return  # already installed; it reads _offscreen_px at build time

    stock_build = maze_mod.MazeWithTargetsArena._build

    @functools.wraps(stock_build)
    def build_with_framebuffer(self, *args, **kwargs):
        stock_build(self, *args, **kwargs)
        visual_global = getattr(self._mjcf_root.visual, "global")  # 'global' is a keyword
        visual_global.offwidth = _offscreen_px
        visual_global.offheight = _offscreen_px

    maze_mod.MazeWithTargetsArena._build = build_with_framebuffer
    maze_mod.MazeWithTargetsArena._framebuffer_patched = True


def scale_wall_blocks():
    """Make the wall-colour partition scale with maze size instead of staying 3x3.

    Two halves, both needed: ``_block_variations`` decides how many regions the entity layer is
    tiled into, and the arena's ``wall_textures`` registry decides which chars have a texture to
    draw (stock registers only ``'0'``-``'9'``, so a finer tiling would KeyError).

    15x15 is untouched by construction -- :func:`~env.blocks.nblocks_for` returns 3 for it and
    the registry keeps ``'0'``-``'9'`` first, so its per-char draws are unchanged.
    Calling this more than once is a no-op.
    """
    if getattr(maze_mod.TextMazeVaryingWalls, "_blocks_scaled", False):
        return

    def scaled_block_variations(self):
        n = self.entity_layer.shape[0]
        nb, chars = nblocks_for(n), block_chars_for(n)
        ivar = 0
        for i in range(nb):
            for j in range(nb):
                self._change_block_char(
                    i * n // nb, (i + 1) * n // nb, j * n // nb, (j + 1) * n // nb, chars[ivar]
                )
                ivar += 1

    stock_build = maze_mod.MazeWithTargetsArena._build

    @functools.wraps(stock_build)
    def build_with_wall_chars(self, *args, **kwargs):
        n = int(kwargs["x_cells"] if "x_cells" in kwargs else args[0])
        stock = kwargs.get("wall_textures")
        if stock:
            # Rebuild the registry in order: '*' and the stock digits first,
            # then one fresh texture collection per extra char.
            wt = {k: v for k, v in stock.items() if k == "*"}
            for ch in wall_chars_for(n):
                wt[ch] = stock.get(ch) or _labmaze_textures.WallTextures(_WALL_STYLE)
            kwargs["wall_textures"] = wt

        stock_build(self, *args, **kwargs)

    maze_mod.TextMazeVaryingWalls._block_variations = scaled_block_variations
    maze_mod.MazeWithTargetsArena._build = build_with_wall_chars
    maze_mod.TextMazeVaryingWalls._blocks_scaled = True


def _is_large(arena):
    """True if this arena's inner size needs the shared-material treatment."""
    return arena.maze.width - 2 > MAX_PER_TILE_MATERIAL_SIZE  # width is the outer size


def _shared_texrepeat(xy_scale):
    """Texture repeats per world unit that match the stock per-geom texrepeat.

    Stock sets ``texrepeat = 2 * half_extent / xy_scale`` per geom, i.e. exactly
    one repeat per ``xy_scale`` world units (one maze cell). ``texuniform`` makes
    texrepeat spatial rather than relative to the geom, so the same density is
    ``1 / xy_scale`` repeats per unit -- independent of the geom it lands on,
    which is what lets a single material serve every tile.
    """
    return [1.0 / xy_scale, 1.0 / xy_scale]


def _shared_floor_variations(self, build_tile_geoms_fn=None):
    """One material per floor variation instead of one per floor tile."""
    _DEFAULT_FLOOR_CHAR = "."
    main_floor_texture = self._floor_textures[0]
    room_floor_textures = self._floor_textures[1:] or [main_floor_texture]

    for i_var, variation in enumerate(_DEFAULT_FLOOR_CHAR + string.ascii_uppercase):
        if variation not in self._maze.variations_layer:
            break

        if build_tile_geoms_fn is None:
            tiles = _covering.make_walls(
                self._maze.variations_layer, wall_char=variation, make_odd_sized_walls=True
            )
        else:
            tiles = build_tile_geoms_fn(wall_char=variation)

        if variation == _DEFAULT_FLOOR_CHAR:
            variation_texture = main_floor_texture
        else:
            variation_texture = room_floor_textures[i_var % len(room_floor_textures)]

        # 'default' rather than the '.' char, which is not a legal mjcf identifier
        # (and must not collide with the room variation named 'D').
        mat_name = "floormat_{}".format(
            "default" if variation == _DEFAULT_FLOOR_CHAR else variation
        )
        self._texturing_material_names.append(mat_name)
        material = self._mjcf_root.asset.add(
            "material",
            name=mat_name,
            texture=variation_texture,
            texrepeat=_shared_texrepeat(self._xy_scale),
            texuniform="true",
        )

        for i, tile in enumerate(tiles):
            tile_mid = _covering.GridCoordinates(
                (tile.start.y + tile.end.y - 1) / 2, (tile.start.x + tile.end.x - 1) / 2
            )
            tile_pos = np.array(
                [
                    (tile_mid.x - self._x_offset) * self._xy_scale,
                    -(tile_mid.y - self._y_offset) * self._xy_scale,
                    0.0,
                ]
            )
            tile_size = np.array(
                [
                    (tile.end.x - tile_mid.x - 0.5) * self._xy_scale,
                    (tile.end.y - tile_mid.y - 0.5) * self._xy_scale,
                    self._xy_scale,
                ]
            )
            if variation == _DEFAULT_FLOOR_CHAR:
                tile_name = "floor_{}".format(i)
            else:
                tile_name = "floor_{}_{}".format(variation, i)

            self._tile_geom_names[tile.start] = tile_name
            self._texturing_geom_names.append(tile_name)
            self._mjcf_root.worldbody.add(
                "geom",
                name=tile_name,
                type="plane",
                material=material,
                pos=tile_pos,
                size=tile_size,
                contype=0,
                conaffinity=0,
            )


def _shared_wall_texturing_planes(self, wall_char, wall_id, wall_pos, wall_size):
    """One material per (wall char, face direction) instead of three per wall block."""
    xyaxes = {
        "x": {-1: [0, -1, 0, 0, 0, 1], 1: [0, 1, 0, 0, 0, 1]},
        "y": {-1: [1, 0, 0, 0, 0, 1], 1: [-1, 0, 0, 0, 0, 1]},
        "z": {-1: [-1, 0, 0, 0, 1, 0], 1: [1, 0, 0, 0, 1, 0]},
    }
    for direction_index, direction in enumerate(("x", "y", "z")):
        index = list(i for i in range(3) if i != direction_index)
        delta_vector = np.array([int(i == direction_index) for i in range(3)])

        # Shared across every wall block of this char, so create it on the first
        # block and look it up thereafter. regenerate() deletes the previous
        # episode's materials before this runs, so find() is the reliable probe.
        material_name = "wallmat{}_{}".format(wall_char, direction)
        mat = self._mjcf_root.find("material", material_name)
        if mat is None:
            self._texturing_material_names.append(material_name)
            mat = self._mjcf_root.asset.add(
                "material",
                name=material_name,
                texture=self._current_wall_texture[wall_char],
                texrepeat=_shared_texrepeat(self._xy_scale),
                texuniform="true",
            )

        for sign, sign_name in zip((-1, 1), ("neg", "pos")):
            if direction == "z" and sign == -1:
                continue

            geom_name = "wall{}_{}_texturing_{}_{}".format(wall_char, wall_id, sign_name, direction)
            self._texturing_geom_names.append(geom_name)
            self._mjcf_root.worldbody.add(
                "geom",
                type="plane",
                name=geom_name,
                pos=(wall_pos + sign * delta_vector * wall_size),
                size=np.concatenate([wall_size[index], [self._xy_scale]]),
                xyaxes=xyaxes[direction][sign],
                material=mat,
                contype=0,
                conaffinity=0,
            )


def share_arena_materials():
    """Make oversized arenas share floor/wall materials instead of one per geom.

    MuJoCo's render context caps a model at 999 materials, and the stock
    dm_control arena spends one per floor tile plus three per wall block, so an
    inner size past ``MAX_PER_TILE_MATERIAL_SIZE`` cannot build a render context
    at all. The shared variants collapse that to one material per floor variation
    and per wall-char face, which is what makes 41x41 and up renderable.

    ``texuniform`` derives texture coordinates from world position rather than
    per-geom, so the texture keeps its density but shifts phase -- visibly
    different frames for the same seed. Both patches therefore dispatch on the
    arena's own size and hand small mazes straight back to the stock code, so
    mazes up to 31x31 keep the stock textures. Calling this more than once is a no-op.
    """
    if getattr(_mazes.MazeWithTargets, "_materials_shared", False):
        return

    stock_floor = maze_mod.MazeWithTargetsArena._make_floor_variations
    stock_wall = _mazes.MazeWithTargets._make_wall_texturing_planes

    @functools.wraps(stock_floor)
    def floor_dispatch(self, *args, **kwargs):
        fn = _shared_floor_variations if _is_large(self) else stock_floor
        return fn(self, *args, **kwargs)

    @functools.wraps(stock_wall)
    def wall_dispatch(self, *args, **kwargs):
        fn = _shared_wall_texturing_planes if _is_large(self) else stock_wall
        return fn(self, *args, **kwargs)

    maze_mod.MazeWithTargetsArena._make_floor_variations = floor_dispatch
    _mazes.MazeWithTargets._make_wall_texturing_planes = wall_dispatch
    _mazes.MazeWithTargets._materials_shared = True
