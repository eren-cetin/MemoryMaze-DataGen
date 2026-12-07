"""Elevated, tilted-down MuJoCo views of the maze, with trajectory overlays.

Every other RGB frame in the package comes from the walker's ``egocentric`` camera,
which is rigidly mounted at eye height with a fixed 5.71 degree downtilt -- its
height/tilt joints are removed at model-build time, so it cannot be raised. This
module renders the same scene from a free camera instead, using dm_control's
:class:`~dm_control.mujoco.engine.MovableCamera`, parametrised as an orbit around a
lookat point: ``(distance, azimuth, elevation)``.

The pixels are MuJoCo's own, so an elevated figure carries the same wall textures and
lighting as the dataset's egocentric frames -- unlike :mod:`render.topdown` and
:mod:`visulization.topdown_svg`, which draw a map rather than render one.

The agent and its path are drawn as decorative geoms appended in a ``scene_callback``
(see :func:`path_overlay` and :func:`camera_glyph`). They are not part of the model, so
nothing here mutates the env.
"""

from __future__ import annotations

import logging
import math
from typing import NamedTuple

import mujoco
import numpy as np

# Via _bootstrap, never straight from dm_control: importing it there is what guarantees
# dm_control lands after MUJOCO_GL is set (see env/_bootstrap.py).
from ..env._bootstrap import mujoco_engine as engine
from .camera import (
    CAMERA_PITCH_DEG,
    DATASET_FORWARD_OFFSET_CELLS,
    EYE_HEIGHT_CELLS,
    FOV_VERTICAL_DEG,
)

log = logging.getLogger(__name__)

# World units per maze cell (memory_maze builds its arena with xy_scale=2.0), and the
# wall height in world units (z_height=1.5). Both mirror render.camera, which states
# them in CELL units; here we need world units, because MuJoCo cameras live in world.
XY_SCALE = 2.0
WALL_HEIGHT_WORLD = 1.5

# The free camera's default lookat is derived from model.stat.center, which the buried
# goal spheres (env.patches.hide_target_objects parks them at z=-50) drag far below the
# floor. Every pose here therefore sets lookat explicitly rather than nudging a default.
_DEFAULT_ELEVATION_DEG = -45.0
_DEFAULT_AZIMUTH_DEG = 90.0
# Slack around the maze once it just fills the frame; 1.12 leaves a small border.
_FRAMING_MARGIN = 1.12


# Same fovy as the egocentric camera (not MuJoCo's 45 degree default), so moving the view
# onto the agent is a pure change of pose. Set on every render (shared model state).
DEFAULT_FOVY_DEG = FOV_VERTICAL_DEG


class OrbitPose(NamedTuple):
    """A free-camera pose: where it looks, and where it sits relative to that point."""

    lookat: tuple[float, float, float]
    distance: float
    azimuth: float
    elevation: float
    fovy: float = DEFAULT_FOVY_DEG


def cell_to_world(xy, n: int) -> np.ndarray:
    """Map maze cell coordinates to MuJoCo world XY.

    Args:
        xy: ``(x, y)`` or ``(T, 2)`` in cell units, the frame ``agent_pos`` uses.
        n: Inner maze size (the ``n`` of an ``n x n`` maze).

    Returns:
        The same shape in world units.
    """
    return (np.asarray(xy, dtype=float) - n / 2.0) * XY_SCALE


def maze_extent_world(n: int) -> float:
    """Side length of the maze in world units, including its border wall ring."""
    return (n + 2) * XY_SCALE


def fit_distance(n: int, fovy_deg: float = DEFAULT_FOVY_DEG, margin=_FRAMING_MARGIN) -> float:
    """How far back the camera must sit for the whole maze to fit the frame.

    Derived from the field of view rather than hard-coded, so widening the lens pulls the
    camera in instead of leaving the maze a speck in the middle of the frame.
    """
    half = maze_extent_world(n) / 2.0
    return margin * half / math.tan(math.radians(fovy_deg) / 2.0)


def default_pose(n: int) -> OrbitPose:
    """An elevated, tilted-down view framing the whole maze from its centre."""
    return OrbitPose(
        lookat=(0.0, 0.0, 0.0),  # the arena is built centred on the world origin
        distance=fit_distance(n),
        azimuth=_DEFAULT_AZIMUTH_DEG,
        elevation=_DEFAULT_ELEVATION_DEG,
    )


def agent_camera_pose(position, direction, n: int, distance: float = 4.0) -> OrbitPose:
    """The free-camera pose that reproduces the agent's own egocentric view.

    Puts the free camera exactly where the walker's ``egocentric`` camera sits -- same
    eye height, same fixed downward tilt, same 80 degree field of view -- so the main
    view shows what the frame-view panel shows. The geometry constants come from
    :mod:`render.camera`, which mirrors the walker XML.

    ``distance`` only decides how far along the view ray the lookat is placed; the
    rendered image does not depend on it, since position and orientation are unchanged.

    Args:
        position: Agent ``(x, y)`` in cell units.
        direction: Heading vector ``(dx, dy)``.
        n: Inner maze size, for the cell->world map.
        distance: Where to park the lookat along the view ray, in world units.
    """
    d = np.asarray(direction, dtype=float)
    yaw = math.atan2(d[1], d[0])
    # The camera sits slightly ahead of the body along the heading (0 for the shipped
    # dataset, see render.camera), and at eye height above the floor.
    eye_cell = np.asarray(position, dtype=float) + DATASET_FORWARD_OFFSET_CELLS * np.array(
        [math.cos(yaw), math.sin(yaw)]
    )
    ex, ey = cell_to_world(eye_cell, n)
    ez = EYE_HEIGHT_CELLS * XY_SCALE

    elevation = -CAMERA_PITCH_DEG  # the mount's fixed downward tilt
    azimuth = math.degrees(yaw)
    e = math.radians(elevation)
    f = np.array([math.cos(e) * math.cos(yaw), math.cos(e) * math.sin(yaw), math.sin(e)])
    return OrbitPose(
        lookat=tuple(np.array([ex, ey, ez]) + distance * f),
        distance=distance,
        azimuth=azimuth,
        elevation=elevation,
        fovy=FOV_VERTICAL_DEG,
    )


def random_pose(n: int, rng, elevation_range=(-70.0, -25.0), distance_jitter=0.25) -> OrbitPose:
    """A random elevated viewpoint: any azimuth, but always looking down at the maze.

    Elevation is confined to a downward band rather than the full sphere -- a camera
    at or below the wall tops sees a wall, not a maze.
    """
    base = default_pose(n)
    lo, hi = elevation_range
    return base._replace(
        fovy=DEFAULT_FOVY_DEG,
        azimuth=float(rng.uniform(0.0, 360.0)),
        elevation=float(rng.uniform(lo, hi)),
        distance=float(base.distance * rng.uniform(1.0 - distance_jitter, 1.0 + distance_jitter)),
    )


# Pinned-camera colours, cycled in order: a greedy max-min CIEDE2000 set (colour-blind
# safe, away from the scene's colours), so every prefix is well separated.
CAMERA_COLORS = (
    (0.00, 0.93, 1.00, 1.0),  #  0 cyan          #00eeff
    (0.75, 0.33, 0.00, 1.0),  #  1 dark orange   #bf5300
    (1.00, 1.00, 0.00, 1.0),  #  2 yellow        #ffff00
    (0.25, 0.40, 1.00, 1.0),  #  3 blue          #4066ff
    (0.06, 0.62, 0.53, 1.0),  #  4 dark teal     #109e86
    (0.52, 0.94, 0.76, 1.0),  #  5 light teal    #84f0c1
    (1.00, 0.55, 0.25, 1.0),  #  6 orange        #ff8c40
    (0.21, 0.65, 0.86, 1.0),  #  7 cyan          #37a4db
    (1.00, 0.25, 0.47, 1.0),  #  8 red           #ff4079
    (0.75, 0.30, 0.61, 1.0),  #  9 dark magenta  #bf4c9d
    (0.19, 0.75, 0.73, 1.0),  # 10 dark teal     #30bfba
    (0.94, 0.52, 0.66, 1.0),  # 11 light red     #f084a8
    (0.00, 1.00, 0.57, 1.0),  # 12 teal          #00ff91
    (0.75, 0.30, 0.33, 1.0),  # 13 dark red      #bf4c54
    (0.40, 1.00, 0.94, 1.0),  # 14 teal          #66fff0
    (0.86, 0.43, 0.00, 1.0),  # 15 orange        #db6e00
    (0.41, 0.48, 0.75, 1.0),  # 16 light blue    #697abf
    (0.00, 0.80, 1.00, 1.0),  # 17 cyan          #00ccff
    (0.09, 0.86, 0.76, 1.0),  # 18 teal          #16dbc1
    (0.10, 0.55, 1.00, 1.0),  # 19 blue          #1a8cff
)
CURRENT_CAMERA_COLOR = (1.0, 1.0, 1.0, 1.0)

# One colour per trajectory leg. White reads on every wall in the palette and on the
# floor, so the forward leg -- the one always present -- takes it; amber is the furthest
# thing from white that is still bright against the maze.
LEG_COLORS = {
    "fwd": (1.00, 1.00, 1.00, 1.0),  # white
    "turn": (0.00, 0.85, 1.00, 1.0),  # cyan, matching topdown_svg's turn leg
    "bwd": (1.00, 0.76, 0.00, 1.0),  # amber
}


def leg_color(leg: str):
    """The colour for one trajectory leg; white for anything unrecognised."""
    return LEG_COLORS.get(leg, CURRENT_CAMERA_COLOR)


def camera_color(index: int) -> tuple[float, float, float, float]:
    """The colour for the ``index``-th pinned camera, cycling when they run out."""
    return CAMERA_COLORS[index % len(CAMERA_COLORS)]


def color_hex(rgba) -> str:
    """``#rrggbb`` for an rgba tuple, so the browser can match a chip to its camera."""
    return "#%02x%02x%02x" % tuple(int(round(255 * c)) for c in rgba[:3])


# MuJoCo adds emission to the lit colour rather than replacing it; scaling the base colour
# by this gain makes an emissive geom render at its rgba (calibrated for the default
# lighting).
EMISSIVE_GAIN = 0.55


def _emissive_rgba(rgba, emission: float):
    """Pre-compensate a colour so an emissive geom renders at that colour, not brighter.

    Only the three colour channels are scaled; alpha is left alone.
    """
    if emission <= 0.0:
        return rgba

    return tuple(c * EMISSIVE_GAIN for c in rgba[:3]) + tuple(rgba[3:])


def _shade(geom, emission: float) -> None:
    """Make a decorative geom self-lit, so scene lighting cannot mute it.

    An overlay shaded like scenery goes dark on whichever side faces away from the
    headlight, which is exactly when it needs to be legible. Emission paints it at full
    colour regardless of the light, and dropping specular kills the highlight that would
    otherwise read as a stray white blob on a thin capsule.
    """
    if emission <= 0.0:
        return

    geom.emission = float(emission)
    geom.specular = 0.0
    geom.shininess = 0.0


def _append_geom(scene, geom_type, size, pos, rgba, emission=0.0) -> bool:
    """Append one decorative geom to ``scene``; False when the scene is full.

    ``scene.geoms`` is only ``ngeom`` long, so the count has to be bumped before the
    new slot is addressed -- indexing at ``ngeom`` first raises IndexError.
    """
    if scene.ngeom >= scene.maxgeom:
        return False

    scene.ngeom += 1
    geom = scene.geoms[scene.ngeom - 1]
    mujoco.mjv_initGeom(
        geom,
        geom_type,
        np.asarray(size, dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.eye(3).flatten(),
        np.asarray(_emissive_rgba(rgba, emission), dtype=np.float32),
    )
    _shade(geom, emission)
    return True


def _append_connector(scene, geom_type, width, start, end, rgba, emission=0.0) -> bool:
    """Append a decorative geom spanning ``start`` -> ``end`` (arrow, capsule, line)."""
    if scene.ngeom >= scene.maxgeom:
        return False

    scene.ngeom += 1
    geom = scene.geoms[scene.ngeom - 1]
    # initGeom first to set the colour and clear the slot; connector then positions and
    # orients it from the two endpoints, so pos/mat here are placeholders.
    mujoco.mjv_initGeom(
        geom, geom_type, np.zeros(3), np.zeros(3), np.eye(3).flatten(),
        np.asarray(_emissive_rgba(rgba, emission), dtype=np.float32),
    )
    mujoco.mjv_connector(
        geom, geom_type, float(width),
        np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64),
    )
    _shade(geom, emission)
    return True


def path_overlay(positions, n: int, rgba=(1.0, 0.15, 0.8, 1.0), radius=0.22, stride=1,
                 max_markers=600):
    """A ``scene_callback`` drawing the walked path as a run of spheres.

    Markers sit just above the floor, so the walls occlude them like the agent.

    Args:
        positions: ``(T, 2)`` agent path in cell units.
        n: Inner maze size, for the cell->world map.
        rgba: Marker colour; off-palette by default so it cannot read as a wall.
        radius: Marker radius in world units.
        stride: Draw every ``stride``-th point. A dense path reads as a solid tube;
            thinning it turns the markers back into discrete beads and lets the floor
            show through.
        max_markers: Hard cap on markers, applied after ``stride``. This is the geom
            budget, not a styling knob -- the scene has a fixed number of free slots.
    """
    pts = np.asarray(positions, dtype=float).reshape(-1, 2)[:: max(1, int(stride))]
    # A second, automatic thinning so a long path cannot exhaust the scene's geoms
    # however the caller set stride.
    cap = max(1, int(np.ceil(len(pts) / max_markers)))
    if cap > 1:
        log.info("path overlay: %d points capped by a further stride of %d -> %d markers",
                 len(pts), cap, len(pts[::cap]))

    world = cell_to_world(pts[::cap], n)
    z = radius

    def draw(physics, scene):
        for wx, wy in world:
            if not _append_geom(scene, mujoco.mjtGeom.mjGEOM_SPHERE,
                                (radius, 0.0, 0.0), (wx, wy, z), rgba):
                log.warning("path overlay truncated: scene reached maxgeom %d", scene.maxgeom)
                break

    return draw


def path_line(positions, n: int, rgba=(1.0, 1.0, 1.0, 1.0), width=0.035, emission=1.0,
              max_segments=600):
    """A ``scene_callback`` drawing the walked path as one continuous thin line.

    The alternative to :func:`path_overlay`'s beads. Ignores the subsample setting
    but is still capped by the scene's geom budget.

    Args:
        positions: ``(T, 2)`` agent path in cell units.
        n: Inner maze size, for the cell->world map.
        rgba: Line colour.
        width: Line thickness in world units.
        emission: Self-lit strength (see :func:`_shade`), so the line stays the colour
            it was asked for instead of going grey on the unlit side of the maze.
        max_segments: Geom budget for the line.
    """
    pts = np.asarray(positions, dtype=float).reshape(-1, 2)
    if len(pts) > 1:
        cap = max(1, int(np.ceil((len(pts) - 1) / max_segments)))
        if cap > 1:
            log.info("path line: %d points capped by a stride of %d -> %d segments",
                     len(pts), cap, len(pts[::cap]) - 1)
            # Keep the true end point, or the line stops short of where the agent did.
            pts = np.vstack([pts[::cap], pts[-1]])

    world = cell_to_world(pts, n)
    # Just clear of the floor, so the line is not z-fighting the floor planes.
    xyz = np.column_stack([world, np.full(len(world), width * 1.2)])

    def draw(physics, scene):
        for a, b in zip(xyz[:-1], xyz[1:]):
            if not _append_connector(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, width,
                                     a, b, rgba, emission):
                log.warning("path line truncated: scene reached maxgeom %d", scene.maxgeom)
                break

    return draw


def camera_glyph(position, direction, n: int, rgba, size_cells=0.4, width=0.05,
                 rim_width=0.1, emission=1.0, stem=True):
    """A ``scene_callback`` drawing the agent's camera as a wireframe frustum.

    An apex at the eye and four struts opening out to the image rectangle, using the
    egocentric camera's real geometry (eye height, 5.71 degree downtilt, 80 degree
    vertical FOV), so the opening shows what that frame could see.

    Args:
        position: Agent ``(x, y)`` in cell units.
        direction: Heading vector ``(dx, dy)``.
        n: Inner maze size, for the cell->world map.
        rgba: Colour for the whole glyph.
        size_cells: Distance from the apex to the image plane, in cells.
        width: Thickness of the four struts, in world units.
        rim_width: Thickness of the image rectangle (bolder than the struts).
        emission: Self-lit strength (see :func:`_shade`); 1.0 renders flat colour.
        stem: Drop a post to the floor with a disc at its foot, to show the cell.
    """
    d = np.asarray(direction, dtype=float)
    yaw = math.atan2(d[1], d[0])
    pitch = math.radians(-CAMERA_PITCH_DEG)
    # A right-handed camera basis: forward, screen-right, and up = right x forward.
    fwd = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw),
                    math.sin(pitch)])
    right = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    up = np.cross(right, fwd)

    ex, ey = cell_to_world(position, n)
    apex = np.array([ex, ey, EYE_HEIGHT_CELLS * XY_SCALE])
    depth = size_cells * XY_SCALE
    half = depth * math.tan(math.radians(FOV_VERTICAL_DEG) / 2.0)  # square sensor
    centre = apex + depth * fwd
    # Anticlockwise from the bottom-left, so consecutive pairs are the rim edges.
    corners = [centre + sw * half * right + sh * half * up
               for sw, sh in ((-1, -1), (1, -1), (1, 1), (-1, 1))]

    foot = np.array([ex, ey, 0.02])
    disc = (rim_width * 3.2, 0.0, 0.02)

    def draw(physics, scene):
        if stem:
            _append_geom(scene, mujoco.mjtGeom.mjGEOM_CYLINDER, disc, foot, rgba, emission)
            _append_connector(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, width * 0.8,
                              foot, apex, rgba, emission)

        _append_geom(scene, mujoco.mjtGeom.mjGEOM_SPHERE,
                     (rim_width * 1.15, 0.0, 0.0), apex, rgba, emission)
        for corner in corners:
            _append_connector(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, width,
                              apex, corner, rgba, emission)
        for a, b in zip(corners, corners[1:] + corners[:1]):
            _append_connector(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, rim_width,
                              a, b, rgba, emission)

    return draw


def combine(*callbacks):
    """Chain ``scene_callback``s, skipping any that are None."""
    active = [c for c in callbacks if c is not None]

    def draw(physics, scene):
        for c in active:
            c(physics, scene)

    return draw


class OrbitRenderer:
    """Renders a built env from free-camera poses, reusing one camera per resolution.

    :class:`~dm_control.mujoco.engine.Camera` fixes its resolution at construction, so
    a new one is built per size and cached; changing the viewpoint then costs only a
    ``set_pose`` and a render, which is what makes interactive orbiting viable.

    A camera also binds its ``scene_callback`` at construction, and callers naturally
    build a fresh closure per frame (one that has captured this frame's overlays). So the
    camera is given a stable dispatcher that reads a mutable slot instead: the overlays
    can change every render without ever invalidating the cache.

    Attributes:
        physics: The dm_control ``Physics`` of the env being viewed.
    """

    def __init__(self, physics):
        self.physics = physics
        self._cache: dict[tuple[int, int], engine.MovableCamera] = {}
        self._callback = None
        self._walker_geoms = self._find_walker_geoms()

    def _find_walker_geoms(self) -> list[int]:
        """Geom ids of the walker body (head, face, neck, shell)."""
        model = self.physics.model
        return [i for i in range(model.ngeom)
                if (model.id2name(i, "geom") or "").startswith("walker/")]

    def set_walker_visible(self, visible: bool) -> None:
        """Show or hide the walker's own body in the render.

        The walker is a real part of the model, not an overlay, so it cannot be dropped
        from the scene callback. Instead its geoms are moved between group 0 (drawn) and
        group 3 (which MuJoCo's default geomgroup does not draw -- the same mechanism
        that already hides the wall collision boxes). Purely a visibility change: the
        body stays in the physics, so poses are unaffected.

        This is model state shared by every render, so callers must set it each time
        rather than only when it changes.
        """
        group = 0 if visible else 3
        for i in self._walker_geoms:
            self.physics.model.geom_group[i] = group

    def _dispatch(self, physics, scene):
        """The cameras' one scene_callback; forwards to whatever this frame set."""
        if self._callback is not None:
            self._callback(physics, scene)

    def render(self, pose: OrbitPose, height: int, width: int, scene_callback=None) -> np.ndarray:
        """Render one frame at ``pose``.

        Args:
            pose: Where to put the camera.
            height: Image height in px.
            width: Image width in px. Both are bounded by the offscreen framebuffer the
                env was built with (see ``env.patches.ensure_offscreen_framebuffer``).
            scene_callback: Optional decorative-geom callback (see :func:`combine`).

        Returns:
            ``(height, width, 3)`` uint8 RGB.
        """
        self._callback = scene_callback
        key = (int(height), int(width))
        if key not in self._cache:
            self._cache[key] = engine.MovableCamera(
                self.physics, height=key[0], width=key[1], scene_callback=self._dispatch
            )

        cam = self._cache[key]
        # The free camera's FOV lives on the model, not the camera object, so it is
        # shared state: set it every render rather than only when it changes, or a pose
        # that widened it (the agent-eye pose) would silently persist into the next one.
        self.physics.model.vis.global_.fovy = float(pose.fovy)
        cam.set_pose(
            lookat=np.asarray(pose.lookat, dtype=float),
            distance=float(pose.distance),
            azimuth=float(pose.azimuth),
            elevation=float(pose.elevation),
        )
        # Camera.render() hands back its own reusable rgb buffer, so two frames from a
        # cached camera would alias -- the earlier one silently changing when the next
        # is drawn. Reusing cameras is the point of this class, so copy on the way out.
        return cam.render().copy()
