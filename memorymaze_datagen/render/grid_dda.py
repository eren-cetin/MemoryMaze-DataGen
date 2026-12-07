"""Exact ray-vs-maze-grid traversal, shared by the depth raycaster and the mask.

An Amanatides-Woo DDA: rather than sampling a ray at fixed intervals, it solves in
closed form for each cell-boundary crossing, so it visits every cell the ray really
passes through. That fixes a class of error no step size removes -- a fixed-step
march misses any wall whose chord is shorter than the step, which happens whenever a
ray grazes a corner.

Cells are unit squares indexed ``[row=y, col=x]``; ``0`` means wall. Out-of-bounds is
solid -- the arena's enclosing ring sits just outside the stored grid.
"""

from __future__ import annotations

import torch

# Worst case is ~94 crossings (30-cell range at the frame corner is ~47 cells of
# path). Exceeding this raises rather than silently reporting "no hit".
_MAX_STEPS = 256

# Checking whether any ray is still walking costs a GPU sync, so batch it.
_LIVENESS_STRIDE = 8


@torch.no_grad()
def first_solid_crossing(wall_flat, grid_hw, ox, oy, dx, dy, t_limit, grid_of_ray=None):
    """Parameter at which each ray first enters a solid cell, or ``inf``.

    Args:
        wall_flat: ``(G, Hg*Wg)`` bool, True where solid. ``G`` is 1 for the usual
            case of one layout shared by every frame.
        grid_hw: ``(Hg, Wg)`` of the layout.
        ox: ``(M,)`` ray origin x, in cells.
        oy: ``(M,)`` ray origin y, in cells.
        dx: ``(M,)`` ray direction x. Not normalized: the returned parameter is in
            units of this direction's length.
        dy: ``(M,)`` ray direction y.
        t_limit: ``(M,)`` parameter beyond which the ray stops mattering -- the floor
            crossing, the wall-top crossing, or a segment endpoint.
        grid_of_ray: ``(M,)`` int64 layout index per ray, or None for all-zeros.

    Returns:
        ``(M,)`` float32 entry parameter of the first solid cell, ``inf`` if the ray
        reaches ``t_limit`` without hitting one.
    """
    grid_h, grid_w = int(grid_hw[0]), int(grid_hw[1])
    inf = float("inf")

    col = torch.floor(ox).long()
    row = torch.floor(oy).long()
    step_col = torch.where(dx >= 0, 1, -1)
    step_row = torch.where(dy >= 0, 1, -1)

    # Parameter of the next boundary crossing on each axis, and the spacing between
    # successive crossings once walking.
    next_x = torch.where(dx > 0, col.to(ox.dtype) + 1.0, col.to(ox.dtype))
    next_y = torch.where(dy > 0, row.to(oy.dtype) + 1.0, row.to(oy.dtype))
    t_next_x = torch.where(dx == 0, inf, (next_x - ox) / dx)
    t_next_y = torch.where(dy == 0, inf, (next_y - oy) / dy)
    t_step_x = torch.where(dx == 0, inf, (1.0 / dx).abs())
    t_step_y = torch.where(dy == 0, inf, (1.0 / dy).abs())

    hit = torch.full_like(ox, inf)
    t_enter = torch.zeros_like(ox)
    live = t_limit > 0

    for step in range(_MAX_STEPS):
        outside = (row < 0) | (row >= grid_h) | (col < 0) | (col >= grid_w)
        flat = row.clamp(0, grid_h - 1) * grid_w + col.clamp(0, grid_w - 1)
        cell = wall_flat[0, flat] if grid_of_ray is None else wall_flat[grid_of_ray, flat]
        solid = outside | cell

        hit = torch.where(live & solid, t_enter, hit)
        live = live & ~solid

        advance_x = t_next_x <= t_next_y
        t_cross = torch.where(advance_x, t_next_x, t_next_y)
        live = live & (t_cross <= t_limit)
        if step % _LIVENESS_STRIDE == 0 and not bool(live.any()):
            return hit

        col = torch.where(live & advance_x, col + step_col, col)
        row = torch.where(live & ~advance_x, row + step_row, row)
        t_enter = torch.where(live, t_cross, t_enter)
        t_next_x = torch.where(live & advance_x, t_next_x + t_step_x, t_next_x)
        t_next_y = torch.where(live & ~advance_x, t_next_y + t_step_y, t_next_y)

    if bool(live.any()):
        raise AssertionError(f"DDA exceeded {_MAX_STEPS} cell crossings; raise the bound")

    return hit


def wall_slab_limits(dz, eye_height, wall_height, max_depth):
    """Parameter range over which a ray can still meet a wall.

    Walls occupy ``Z in [0, wall_height]`` and the camera sits inside that slab, so a
    descending ray stops mattering once it reaches the floor and an ascending one
    once it clears the wall tops.

    Args:
        dz: ``(M,)`` vertical ray direction component.
        eye_height: Camera height above the floor, in cells.
        wall_height: Wall top above the floor, in cells.
        max_depth: Range beyond which a ray counts as sky.

    Returns:
        ``(t_limit, t_floor)`` -- where to stop walking cells, and where the floor
        plane is crossed (``inf`` if the ray never descends).
    """
    inf = float("inf")
    t_floor = torch.where(dz < 0, -float(eye_height) / dz, torch.full_like(dz, inf))
    t_above = torch.where(
        dz > 0, (float(wall_height) - float(eye_height)) / dz, torch.full_like(dz, inf)
    )
    t_limit = torch.minimum(torch.minimum(t_floor, t_above), torch.full_like(dz, max_depth))
    return t_limit, t_floor
