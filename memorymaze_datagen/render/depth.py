"""Ground-truth metric depth maps for Memory Maze frames from the maze topology.

Given the static ``maze_layout`` grid plus the per-frame agent pose, every
frame's camera is fully determined, so the maze geometry is raycast into a
metric depth map -- no learned model needed.

Geometry conventions:
  - ``maze_layout`` is (n, n) uint8 with ``1`` = floor (navigable) and
    ``0`` = wall. Indexed ``maze_layout[int(y), int(x)]`` where ``(x, y)`` is
    ``agent_pos`` in cell units (range [0, n]).
  - Work in the maze's own 3D frame ``(X=x_maze, Y=y_maze, Z=up)``: floor is
    the plane ``Z = 0``, walls are axis-aligned unit-cell boxes spanning
    ``Z in [0, wall_height]``, and there is no ceiling (rays that clear every
    wall reach the open sky = ``max_depth``).
  - The camera sits at ``(px, py, eye_height)`` displaced ``forward_offset``
    along the heading, looking along the agent heading ``(ax, ay)``. The
    image-aligned camera basis is ``right = (ay, -ax, 0)``,
    ``down = (0, 0, -1)``, ``forward = (ax, ay, 0)``, so the depth map is
    pixel-aligned with the rendered RGB frame.

Camera defaults: see :mod:`render.camera`. All lengths are in maze cells, so depth
is metric in cells.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib
import numpy as np
import torch

from .grid_dda import first_solid_crossing, wall_slab_limits
from .rays import camera_origins, normalized_headings, pixel_offsets, ray_directions

if TYPE_CHECKING:
    from ..config import RenderConfig

# Sentinel for "no geometry hit" (open sky). Callers can remap as needed.
SKY_DEPTH = float("inf")


def border_ring_px(show_borders: bool, resolution: int) -> int:
    """Width of the target-colour ring, which depth must blank to stay aligned.

    memory_maze sizes the ring it paints as ``int(2*sqrt(res//64))``, so it grows
    with resolution (2px at 64/128, 4px at 256); a fixed 2px misaligns above that.
    """
    if not show_borders:
        return 0

    return int(2 * np.sqrt(int(resolution) // 64))


@torch.no_grad()
def compute_zdepth_maps(
    maze_layout: np.ndarray | torch.Tensor,
    cam_pos: np.ndarray | torch.Tensor,
    cam_dir: np.ndarray | torch.Tensor,
    render: "RenderConfig",
    height: int | None = None,
    width: int | None = None,
    border_px: int | None = None,
    sky_value: float = SKY_DEPTH,
) -> torch.Tensor:
    """Raycast metric perspective z-depth maps for a batch of maze frames.

    For every pixel a ray is cast from the camera into the maze until it
    first hits a wall side-face, the floor, or exits to the sky. The
    returned value is the camera-space z (perspective depth), in maze-cell
    units, of that first hit.

    Args:
        maze_layout: ``(Hg, Wg)`` or ``(N, Hg, Wg)`` grid; ``0`` = wall,
            non-zero = floor. A single grid is broadcast across all frames.
        cam_pos: ``(N, 2)`` agent ``(x, y)`` position in cell units.
        cam_dir: ``(N, 2)`` agent heading ``(cos, sin)`` (need not be unit).
        render: Render config supplying the camera model, the march settings and
            the device (see :class:`memorymaze_datagen.config.RenderConfig`).
        height: Output height in pixels; defaults to ``render.resolution``. Pass
            it when the frames come from a stored dataset rather than a rollout.
        width: Output width in pixels; defaults to ``render.resolution``.
        border_px: Width of the outer ring forced to ``sky_value``, masking the
            painted target border that is not real geometry. Defaults to
            ``render.depth.border_px``, or -- when that is null -- to the ring
            :func:`border_ring_px` derives from the frame size.
        sky_value: Depth assigned to rays that never hit geometry.

    Returns:
        ``(N, height, width)`` float32 perspective z-depth, with ``sky_value``
        where no geometry was hit.
    """
    height = int(render.resolution if height is None else height)
    width = int(render.resolution if width is None else width)
    if border_px is None:
        border_px = render.depth.border_px
        if border_px is None:
            border_px = border_ring_px(render.show_borders, height)
    border_px = int(border_px)

    cam = render.camera
    fov_vertical_deg = cam.fov_vertical_deg
    eye_height = cam.eye_height
    wall_height = cam.wall_height
    pitch_deg = cam.pitch_deg
    forward_offset = cam.forward_offset
    max_depth = render.depth.max_depth
    march_step = render.depth.march_step

    device = render.depth.device
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(device)

    dir2 = normalized_headings(cam_dir, device=device)  # (N, 2)
    origins = camera_origins(cam_pos, dir2, eye_height, forward_offset)  # (N, 3)
    n_frames = dir2.shape[0]

    ml = torch.as_tensor(np.asarray(maze_layout), device=device)
    if ml.ndim == 2:
        ml = ml.unsqueeze(0).expand(n_frames, -1, -1)

    wall = ml == 0  # (N, Hg, Wg) bool; True where solid
    Hg, Wg = wall.shape[-2:]

    # Pixel-center UV in [0, 1] (v grows downward) and the per-pixel ray through it.
    # Both come from render/rays.py, which is also what the visibility mask projects
    # through -- the camera model lives in exactly one place (see render/camera.py).
    xc, yc = pixel_offsets(height, width, fov_vertical_deg, device=device)
    dx, dy, dz = ray_directions(dir2, xc, yc, pitch_deg)  # (N,H,W), (N,H,W), (H,W)

    # Ray origin = the CAMERA, not the walker root body that agent_pos reports; the z
    # component is the same for every frame, so it stays a scalar and Z stays (H, W).
    ox = origins[:, 0].view(n_frames, 1, 1)
    oy = origins[:, 1].view(n_frames, 1, 1)
    oz = float(origins[0, 2])

    if render.depth.exact:
        depth = _dda_depth(
            wall, ox, oy, dx, dy, dz, oz, wall_height, max_depth, sky_value,
            n_frames, height, width,
        )
        return _blank_border(depth, border_px, sky_value)

    depth = torch.full(
        (n_frames, height, width), float(sky_value), device=device, dtype=torch.float32
    )
    hit = torch.zeros((n_frames, height, width), device=device, dtype=torch.bool)

    n_steps = int(np.ceil(max_depth / march_step))
    for k in range(1, n_steps + 1):
        s = k * march_step
        X = ox + s * dx
        Y = oy + s * dy
        Z = oz + s * dz

        in_bounds = (X >= 0) & (X < Wg) & (Y >= 0) & (Y < Hg)
        col = X.clamp(0, Wg - 1).long()
        row = Y.clamp(0, Hg - 1).long()
        cell_wall = torch.gather(
            wall.reshape(n_frames, -1), 1, (row * Wg + col).reshape(n_frames, -1)
        )
        cell_wall = cell_wall.reshape(n_frames, height, width)

        # The dataset's maze_layout is the inner n x n grid; the maze's enclosing
        # outer wall ring lives just outside it (agent_pos stays in [0, Wg)).
        # So out-of-bounds counts as a solid boundary wall (same height) -- not
        # sky -- otherwise rays along the perimeter escape and the leftmost/
        # rightmost boundary walls go missing.
        solid = cell_wall | ~in_bounds
        wall_hit = solid & (Z >= 0) & (Z <= wall_height)
        # Floor plane Z=0 is global (no in_bounds gate): any ray reaching Z<=0 is
        # descending, and since eye_height < wall_height it can never have cleared
        # a wall top, so it has already hit a wall first where one exists. Gating
        # on in_bounds instead leaves a 1-step gap at the floor/boundary-wall
        # corner (ray exits the grid and drops below Z=0 in the same march step).
        floor_hit = Z <= 0
        event = (wall_hit | floor_hit) & ~hit

        depth = torch.where(event, torch.full_like(depth, s), depth)
        hit |= event
        if bool(hit.all()):
            break

    return _blank_border(depth, border_px, sky_value)


def _blank_border(depth, border_px, sky_value):
    """Force the outer ring to sky, covering memory_maze's painted target border."""
    if border_px > 0:
        b = int(border_px)
        depth[:, :b, :] = sky_value
        depth[:, -b:, :] = sky_value
        depth[:, :, :b] = sky_value
        depth[:, :, -b:] = sky_value

    return depth


def _dda_depth(
    wall, ox, oy, dx, dy, dz, oz, wall_height, max_depth, sky_value,
    n_frames, height, width,
):
    """Exact perspective z-depth by grid traversal (see :mod:`render.grid_dda`).

    Walks the cells each ray actually crosses instead of sampling it at fixed
    intervals, so a wall is never tunnelled through no matter how shallowly the ray
    grazes it. The camera sits inside the wall slab, so a ray can only meet a wall
    before it reaches the floor (descending) or clears the wall tops (ascending) --
    which is what bounds the walk.
    """
    grid_hw = wall.shape[-2:]
    wall_flat = wall.reshape(n_frames, -1)
    frame_of_ray = (
        torch.arange(n_frames, device=wall.device)
        .view(-1, 1, 1)
        .expand(n_frames, height, width)
        .reshape(-1)
    )

    fx = ox.expand(n_frames, height, width).reshape(-1)
    fy = oy.expand(n_frames, height, width).reshape(-1)
    fdx = dx.expand(n_frames, height, width).reshape(-1)
    fdy = dy.expand(n_frames, height, width).reshape(-1)
    fdz = dz.expand(n_frames, height, width).reshape(-1)

    t_limit, t_floor = wall_slab_limits(fdz, oz, wall_height, max_depth)
    t_wall = first_solid_crossing(
        wall_flat, grid_hw, fx, fy, fdx, fdy, t_limit, grid_of_ray=frame_of_ray
    )

    depth = torch.minimum(t_wall, t_floor)
    depth = torch.where(depth <= max_depth, depth, torch.full_like(depth, float(sky_value)))
    return depth.reshape(n_frames, height, width)


def colorize_depth(
    depth: np.ndarray, max_depth: float = 30.0, vis_max: float | None = None
) -> np.ndarray:
    """Colorize ``(T, H, W)`` metric depth into ``(T, H, W, 3)`` uint8 frames.

    Near surfaces map to warm colors and far ones to cool (matplotlib ``turbo``
    over inverse depth); sky / non-finite depth renders black. Pass a fixed
    ``vis_max`` (cells) to keep the color scale stable across frames.
    """
    depth = np.asarray(depth)
    finite = np.isfinite(depth) & (depth < max_depth)
    if vis_max is None:
        vis_max = float(np.percentile(depth[finite], 99)) if finite.any() else max_depth
    vis_max = max(vis_max, 1e-3)

    d = np.clip(depth, 0.0, vis_max) / vis_max  # 0 = near, 1 = far
    colors = matplotlib.colormaps["turbo"](1.0 - d)[..., :3]  # near = red
    colors[~finite] = 0.0  # sky -> black
    return (colors * 255.0).clip(0, 255).astype(np.uint8)
