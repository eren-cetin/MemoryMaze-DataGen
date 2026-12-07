"""Per-pixel "did the agent already see this?" masks, decided exactly.

A there-and-back episode only observes part of the maze on the way out, so scoring a
model on the turn and reverse legs is only meaningful over pixels whose surface the
forward leg genuinely saw. A pixel is seen iff, for at least one forward frame, its
surface point is in front of that camera, inside its image, and unoccluded:

  1. **Unproject** ``P = origin_t + depth[t, v, u] * dir_t(v, u)``. The directions
     from :func:`render.rays.ray_directions` are unnormalized, which is why the
     stored depth is perspective z and this is a plain multiply.
  2. **Project** into reference camera ``s`` and test the frustum, excluding the
     border ring -- memory_maze paints over it, so it shows nothing.
  3. **Occlude** by walking the maze between the two (:mod:`render.grid_dda`).

The walk can be 2D: the camera sits below the wall tops and surface points lie on a
wall face or the floor, so a solid cell crossed in XY always blocks.
:func:`seen_mask_against` asserts that precondition.

Three states, not a bool: "not seen" and "nothing is there" differ, and only the
first should count against a model. Sky and the border ring are :data:`NO_GEOMETRY`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from .depth import border_ring_px
from .grid_dda import first_solid_crossing
from .rays import (
    as_float_tensor,
    camera_basis,
    camera_origins,
    focal_norm,
    normalized_headings,
    pixel_offsets,
    ray_directions,
)

if TYPE_CHECKING:
    from ..config import RenderConfig

# Mask codes. Kept as plain ints so they survive the round trip through a uint8
# .npy in the WebDataset shards; the encoding is also recorded in each sample's json.
UNSEEN = 0
SEEN = 1
NO_GEOMETRY = 2

# A point must be at least this far in front of a reference camera to project into
# it at all; below that the perspective divide is meaningless.
_Z_EPS = 1e-4

# Stop the occlusion walk this far (in cells) short of the surface point, which
# otherwise occludes itself: the point sits exactly on the face of a solid cell.
_SURFACE_BACKOFF = 1e-3


def _resolve_device(render: "RenderConfig") -> torch.device:
    """The device the mask is computed on, defaulting to the depth raycaster's."""
    device = render.visibility.device or render.depth.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    return torch.device(device)


def _has_geometry(depth: torch.Tensor, max_depth: float) -> torch.Tensor:
    """True where a pixel shows a real surface, matching ``colorize_depth``'s test.

    Sky is ``inf`` and the blanked border ring inherits it, so both fall out here;
    the ``max_depth`` bound also catches datasets that stored a finite sky sentinel.
    """
    return torch.isfinite(depth) & (depth < max_depth)


@torch.no_grad()
def seen_mask_against(
    maze_layout,
    query_pos,
    query_dir,
    query_depth,
    ref_pos,
    ref_dir,
    render: "RenderConfig",
    border_px: int | None = None,
) -> torch.Tensor:
    """Mask the query frames against an arbitrary set of reference frames.

    The kernel behind :func:`forward_leg_seen_masks`, kept general (and free of any
    leg structure) so it can be pointed at hand-built poses in tests.

    Note there is no ``ref_depth``: occlusion is settled against the maze itself, so
    the reference frames need only their poses.

    Args:
        maze_layout: ``(Hg, Wg)`` grid, ``0`` = wall. Out-of-bounds counts as solid,
            matching :mod:`render.depth`.
        query_pos: ``(Nq, 2)`` agent ``(x, y)`` in cells for the frames to mask.
        query_dir: ``(Nq, 2)`` headings for those frames.
        query_depth: ``(Nq, H, W)`` z-depth in cells, ``inf`` = sky.
        ref_pos: ``(Nr, 2)`` positions of the observing frames.
        ref_dir: ``(Nr, 2)`` headings of the observing frames.
        render: Render config supplying the camera model and ``depth.max_depth``.
        border_px: Ring excluded from the reference frames, because memory_maze
            paints over it and it therefore shows nothing. Defaults to the ring
            :func:`render.depth.border_ring_px` blanks.

    Returns:
        ``(Nq, H, W)`` uint8 of :data:`UNSEEN` / :data:`SEEN` / :data:`NO_GEOMETRY`.
    """
    cam = render.camera
    device = _resolve_device(render)
    max_depth = float(render.depth.max_depth)
    assert cam.eye_height <= cam.wall_height, (
        f"the 2D occlusion walk needs eye_height ({cam.eye_height}) <= wall_height "
        f"({cam.wall_height}); a camera above the walls can see over them"
    )

    q_depth = as_float_tensor(query_depth, device)
    n_query, height, width = q_depth.shape
    n_ref = len(np.asarray(ref_pos))

    if border_px is None:
        border_px = render.depth.border_px
        if border_px is None:
            border_px = border_ring_px(render.show_borders, height)

    margin = int(border_px)
    geometry = _has_geometry(q_depth, max_depth)
    if n_ref == 0 or n_query == 0:
        return torch.where(geometry, UNSEEN, NO_GEOMETRY).to(torch.uint8)

    # --- Unproject every query pixel into the maze frame. -------------------------
    q_head = normalized_headings(query_dir, device=device)
    q_orig = camera_origins(query_pos, q_head, cam.eye_height, cam.forward_offset)
    xc, yc = pixel_offsets(height, width, cam.fov_vertical_deg, device=device)
    dx, dy, dz = ray_directions(q_head, xc, yc, cam.pitch_deg)

    z_q = torch.where(geometry, q_depth, torch.zeros_like(q_depth))
    p_x = (q_orig[:, 0].view(-1, 1, 1) + z_q * dx).reshape(-1)
    p_y = (q_orig[:, 1].view(-1, 1, 1) + z_q * dy).reshape(-1)
    p_z = (q_orig[:, 2].view(-1, 1, 1) + z_q * dz).reshape(-1)

    # Other half of the 2D reduction's precondition: points must be in the wall slab
    # too, else a segment could rise over a wall and the XY-only walk would be wrong.
    slab = p_z[geometry.reshape(-1)]
    if slab.numel():
        assert float(slab.min()) >= -1e-3 and float(slab.max()) <= cam.wall_height + 1e-3, (
            "a surface point lies outside [0, wall_height]; the 2D occlusion walk is "
            "invalid for this depth map -- was it raycast with a different camera?"
        )

    # --- Reference cameras. -------------------------------------------------------
    r_head = normalized_headings(ref_dir, device=device)
    r_orig = camera_origins(ref_pos, r_head, cam.eye_height, cam.forward_offset)
    right, down, forward = camera_basis(r_head, cam.pitch_deg)
    f = focal_norm(cam.fov_vertical_deg)

    grid = torch.as_tensor(np.asarray(maze_layout), device=device)
    # A per-frame (N, Hg, Wg) stack would flatten into frame 0's maze for every ray,
    # which is silently wrong rather than an error. The layout is shared per episode.
    assert grid.ndim == 2, f"maze_layout must be a single (Hg, Wg) grid, got {tuple(grid.shape)}"
    wall_flat = (grid == 0).reshape(1, -1)
    grid_hw = grid.shape

    # Only pixels that show something can be seen, and a pixel needs just one
    # witness -- so resolved points drop out and later reference frames get cheaper.
    pending = geometry.reshape(-1).nonzero(as_tuple=True)[0]
    seen_flat = torch.zeros(p_x.shape, dtype=torch.bool, device=device)

    start = 0
    while start < n_ref and len(pending) > 0:
        # Recomputed each round: as points resolve, more frames fit in a batch. A
        # range() step would be fixed at the first count, so batches would overlap.
        stop = min(start + _ref_chunk(render, len(pending)), n_ref)
        newly = _witnessed_by(
            wall_flat, grid_hw, p_x[pending], p_y[pending], p_z[pending],
            r_orig[start:stop], right[start:stop], down[start:stop], forward[start:stop],
            f, height, width, margin,
        )
        seen_flat[pending[newly]] = True
        pending = pending[~newly]
        start = stop

    seen = seen_flat.reshape(n_query, height, width)
    return torch.where(geometry, torch.where(seen, SEEN, UNSEEN), NO_GEOMETRY).to(torch.uint8)


def _ref_chunk(render: "RenderConfig", n_pending: int) -> int:
    """Reference frames per batch, so ``n_refs * n_points`` stays within budget."""
    return max(1, int(render.visibility.chunk_elems) // max(1, n_pending))


def _witnessed_by(
    wall_flat, grid_hw, p_x, p_y, p_z, origins, right, down, forward, f, height, width, margin
):
    """True for each point that at least one of these cameras both frames and sees.

    Args:
        wall_flat: ``(1, Hg*Wg)`` bool, True where solid.
        grid_hw: ``(Hg, Wg)`` of the layout.
        p_x: ``(P,)`` point x in cells.
        p_y: ``(P,)`` point y in cells.
        p_z: ``(P,)`` point z in cells.
        origins: ``(S, 3)`` camera positions.
        right: ``(S, 3)`` camera right axes.
        down: ``(S, 3)`` camera down axes.
        forward: ``(S, 3)`` camera forward axes.
        f: Normalized focal length.
        height: Image height in pixels.
        width: Image width in pixels.
        margin: Border ring excluded from the frustum.

    Returns:
        ``(P,)`` bool.
    """
    def per_cam(col):
        return col.view(-1, 1)

    w_x = p_x.unsqueeze(0) - per_cam(origins[:, 0])  # (S, P)
    w_y = p_y.unsqueeze(0) - per_cam(origins[:, 1])
    w_z = p_z.unsqueeze(0) - per_cam(origins[:, 2])

    z = w_x * per_cam(forward[:, 0]) + w_y * per_cam(forward[:, 1]) + w_z * per_cam(forward[:, 2])
    z_div = z.clamp(min=_Z_EPS)  # keeps the divide finite for points behind the camera
    x_r = w_x * per_cam(right[:, 0]) + w_y * per_cam(right[:, 1]) + w_z * per_cam(right[:, 2])
    y_r = w_x * per_cam(down[:, 0]) + w_y * per_cam(down[:, 1]) + w_z * per_cam(down[:, 2])

    # Inverse of pixel_offsets: UV in [0, 1] back to a pixel index. The height/width
    # factor undoes that function's aspect scaling, and is exactly 1 when square.
    col = ((0.5 + f * x_r / z_div * (height / width)) * width - 0.5).round()
    row = ((0.5 + f * y_r / z_div) * height - 0.5).round()
    in_frame = (
        (z > _Z_EPS)
        & (col >= margin) & (col < width - margin)
        & (row >= margin) & (row < height - margin)
    )
    del x_r, y_r, col, row, z, z_div, w_z

    if not bool(in_frame.any()):
        return torch.zeros(p_x.shape, dtype=torch.bool, device=p_x.device)

    # Segment parameterized on [0, 1], stopping just short of the surface so it does
    # not occlude itself. Pairs that failed the frustum get a zero-length segment,
    # which the DDA retires on its first liveness check -- cheaper than compacting
    # the candidates out, and it keeps every array rectangular.
    span = torch.sqrt(w_x * w_x + w_y * w_y)
    t_limit = torch.where(
        in_frame & (span > _SURFACE_BACKOFF),
        1.0 - _SURFACE_BACKOFF / span.clamp(min=1e-12),
        torch.zeros_like(span),
    )
    blocked_at = first_solid_crossing(
        wall_flat, grid_hw,
        per_cam(origins[:, 0]).expand_as(w_x), per_cam(origins[:, 1]).expand_as(w_y),
        w_x, w_y, t_limit,
    )
    return (in_frame & (blocked_at > t_limit)).any(dim=0)


@torch.no_grad()
def forward_leg_seen_masks(
    maze_layout, cam_pos, cam_dir, depth, render: "RenderConfig", n_forward: int,
    border_px: int | None = None,
) -> torch.Tensor:
    """Mask a whole episode against its own forward leg.

    Frames ``[0, n_forward)`` are the reference set and every frame of the episode
    gets a mask, so the result slices by leg exactly like ``rgb`` and ``depth`` do.
    The forward leg's own frames are filled in directly rather than reprojected:
    a reference frame is a member of the reference set, so whatever it shows was by
    definition observed during the forward leg.

    Args:
        maze_layout: ``(Hg, Wg)`` grid, ``0`` = wall.
        cam_pos: ``(T, 2)`` agent ``(x, y)`` in cells for the whole episode.
        cam_dir: ``(T, 2)`` headings for the whole episode.
        depth: ``(T, H, W)`` z-depth in cells, ``inf`` = sky.
        render: Render config; see :func:`seen_mask_against`.
        n_forward: Number of leading frames that make up the forward leg.
        border_px: Reference ring to exclude; defaults to the blanked one.

    Returns:
        ``(T, H, W)`` uint8 of :data:`UNSEEN` / :data:`SEEN` / :data:`NO_GEOMETRY`.
    """
    device = _resolve_device(render)
    depth = as_float_tensor(depth, device)
    cam_pos = np.asarray(cam_pos)
    cam_dir = np.asarray(cam_dir)
    n_forward = int(n_forward)

    mask = torch.empty(depth.shape, dtype=torch.uint8, device=device)
    fwd = _has_geometry(depth[:n_forward], float(render.depth.max_depth))
    mask[:n_forward] = torch.where(fwd, SEEN, NO_GEOMETRY).to(torch.uint8)

    if n_forward < depth.shape[0]:
        rest = slice(n_forward, None)
        mask[rest] = seen_mask_against(
            maze_layout, cam_pos[rest], cam_dir[rest], depth[rest],
            cam_pos[:n_forward], cam_dir[:n_forward], render, border_px=border_px,
        )

    return mask


def colorize_seen_mask(mask: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Overlay a seen mask on the RGB frames for eyeballing.

    Observed pixels keep their colour, never-observed ones are tinted red, and
    pixels with no geometry go dark grey.

    Args:
        mask: ``(T, H, W)`` uint8 mask codes.
        rgb: ``(T, H, W, 3)`` uint8 frames the mask belongs to.

    Returns:
        ``(T, H, W, 3)`` uint8 frames.
    """
    mask = np.asarray(mask)
    out = np.asarray(rgb).astype(np.float32)

    unseen = mask == UNSEEN
    out[unseen] = 0.35 * out[unseen] + 0.65 * np.array([220.0, 40.0, 40.0])
    out[mask == NO_GEOMETRY] = 40.0
    return out.clip(0, 255).astype(np.uint8)
