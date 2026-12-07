"""The Memory Maze camera as torch tensors: poses in, per-pixel rays out.

:mod:`render.camera` holds the constants and stays import-light (``config`` depends
on it); this is the torch half, turning poses into origins, an image-aligned basis
and per-pixel rays.

Conventions (shared with :mod:`render.depth`):
  - Maze frame ``(X=x_cell, Y=y_cell, Z=up)``: floor at ``Z = 0``, walls are unit
    cells spanning ``Z in [0, wall_height]``, no ceiling.
  - Pixel-center UV in ``[0, 1]``, ``v`` growing downward, aligned with the RGB.
  - Ray directions are **not** normalized: forward's coefficient stays 1, so the
    parameter along a ray is perspective z-depth, not range.
"""

from __future__ import annotations

import numpy as np
import torch


def focal_norm(fov_vertical_deg: float) -> float:
    """Normalized focal length ``0.5 / tan(fov / 2)`` for square pixels.

    Normalized means "in units of the image side", matching the ``[0, 1]`` UV grid
    :func:`pixel_offsets` builds; ``render/plucker.py:build_intrinsics`` uses the
    same convention.
    """
    return float(0.5 / np.tan(np.radians(fov_vertical_deg) / 2.0))


def as_float_tensor(x, device=None) -> torch.Tensor:
    """A float32 tensor on ``device`` from an array, a list or another tensor."""
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=torch.float32)

    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)


def normalized_headings(cam_dir, device=None) -> torch.Tensor:
    """``(N, 2)`` float32 unit headings from possibly unnormalized ``agent_dir``."""
    d = as_float_tensor(cam_dir, device)
    return d / d.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def camera_basis(headings: torch.Tensor, pitch_deg: float):
    """Image-aligned camera basis in the maze frame, one per frame.

    For a level camera the basis is ``right = (ay, -ax, 0)``, ``down = (0, 0, -1)``,
    ``forward = (ax, ay, 0)``; the fixed downward mount pitch then rotates ``forward``
    and ``down`` about ``right``::

        forward = cos(p) * forward0 + sin(p) * down0
        down    = -sin(p) * forward0 + cos(p) * down0

    The right-vector sign matches the rendered RGB's horizontal handedness.

    Args:
        headings: ``(N, 2)`` unit headings, from :func:`normalized_headings`.
        pitch_deg: Downward mount tilt in degrees (positive looks down).

    Returns:
        ``(right, down, forward)``, each ``(N, 3)`` float32 and orthonormal. The
        ``Z`` components are frame-invariant -- the heading is yaw-only -- which
        callers may exploit to keep vertical terms unbroadcast.
    """
    ax = headings[:, 0:1]
    ay = headings[:, 1:2]
    cp = float(np.cos(np.radians(pitch_deg)))
    sp = float(np.sin(np.radians(pitch_deg)))

    right = torch.cat([ay, -ax, torch.zeros_like(ax)], dim=1)
    down = torch.cat([-ax * sp, -ay * sp, torch.full_like(ax, -cp)], dim=1)
    forward = torch.cat([ax * cp, ay * cp, torch.full_like(ax, -sp)], dim=1)
    return right, down, forward


def camera_origins(
    cam_pos, headings: torch.Tensor, eye_height: float, forward_offset: float
) -> torch.Tensor:
    """``(N, 3)`` camera positions in the maze frame.

    ``agent_pos`` reports the walker ROOT BODY, not the camera, so the origin is
    pushed ``forward_offset`` cells along the heading. The offset lives in the
    un-pitched head-body frame, i.e. it is horizontal -- it uses the heading rather
    than the pitched optical axis.
    """
    pos = as_float_tensor(cam_pos, headings.device)
    ox = pos[:, 0] + forward_offset * headings[:, 0]
    oy = pos[:, 1] + forward_offset * headings[:, 1]
    return torch.stack([ox, oy, torch.full_like(ox, float(eye_height))], dim=1)


def pixel_offsets(height: int, width: int, fov_vertical_deg: float, device=None):
    """Per-pixel ``(right, down)`` offsets at unit forward distance.

    Returns ``(xc, yc)``, each ``(height, width)`` float32: the camera-space right
    and down components of the ray through each pixel center, given that its forward
    component is 1. Only the vertical FoV is fixed; with square pixels the horizontal
    one widens by the aspect ratio, which is 1.0 for every render in this repo.
    """
    vv = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / height
    uu = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / width
    v_grid, u_grid = torch.meshgrid(vv, uu, indexing="ij")  # (H, W)

    f = focal_norm(fov_vertical_deg)
    return (u_grid - 0.5) * (width / height) / f, (v_grid - 0.5) / f


def ray_directions(headings: torch.Tensor, xc: torch.Tensor, yc: torch.Tensor, pitch_deg: float):
    """Per-pixel ray directions in the maze frame, as ``(dx, dy, dz)`` components.

    ``dir = xc * right + yc * down + 1 * forward`` -- forward's coefficient stays 1
    and the basis is orthonormal, so a march parameter along ``dir`` is the
    perspective z-depth, not the ray range.

    Args:
        headings: ``(N, 2)`` unit headings, from :func:`normalized_headings`.
        xc: ``(H, W)`` right offsets from :func:`pixel_offsets`.
        yc: ``(H, W)`` down offsets from :func:`pixel_offsets`.
        pitch_deg: Downward mount tilt in degrees.

    Returns:
        ``(dx, dy, dz)``; ``dx`` and ``dy`` are ``(N, H, W)`` while ``dz`` is
        ``(H, W)`` -- the vertical component does not depend on the yaw-only
        heading, so it is left unbroadcast and callers rely on broadcasting.
    """
    right, down, forward = camera_basis(headings, pitch_deg)
    n = headings.shape[0]

    def per_frame(component):
        return component.view(n, 1, 1)

    dx = xc * per_frame(right[:, 0]) + yc * per_frame(down[:, 0]) + per_frame(forward[:, 0])
    dy = xc * per_frame(right[:, 1]) + yc * per_frame(down[:, 1]) + per_frame(forward[:, 1])
    # right_z is exactly 0 and down_z / forward_z are the same for every frame.
    dz = yc * float(down[0, 2]) + float(forward[0, 2])
    return dx, dy, dz
