"""Top-down (bird's-eye) map renderer for a Memory Maze episode.

Given the static ``maze_layout`` plus the per-frame agent pose -- exactly what
the dataset already stores -- draws a map with the path travelled so far and
the agent. Convention: ``maze_layout`` is ``1`` = floor, ``0`` = wall (the
``memory_maze`` convention).
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw


def topdown_video_from_poses(
    maze_layout: np.ndarray,
    positions: np.ndarray,
    directions: np.ndarray,
    size: int = 256,
    n_forward: int | None = None,
) -> np.ndarray:
    """Render a top-down map video from a maze layout and per-frame agent pose.

    Draws the static maze once (walls dark, floor light), then per frame
    overlays the path travelled so far and the agent (yellow dot + red heading
    line). With ``n_forward`` the forward leg is drawn blue and the return leg
    orange.

    Args:
        maze_layout: ``(Hg, Wg)`` grid, ``1`` = floor, ``0`` = wall.
        positions: ``(T, 2)`` agent ``(x, y)`` in cell units.
        directions: ``(T, 2)`` agent heading vectors.
        size: Output pixel side length.
        n_forward: Frame count of the forward leg, to two-tone the trail.

    Returns:
        ``(T, size, size, 3)`` uint8, channels-last (ready for ``write_video``).
    """
    maze = np.asarray(maze_layout)
    pos = np.asarray(positions, dtype=np.float32)
    fwd = np.asarray(directions, dtype=np.float32)
    T = pos.shape[0]
    Mh, Mw = maze.shape
    M = max(Mh, Mw)
    cell = max(1, size // M)
    grid_px = cell * M
    pad = (size - grid_px) // 2

    # agent_pos is in cell units in [0, M]; flip y so "up" is up in the image.
    def to_img(p):
        ix = pad + (p[0] / M) * grid_px
        iy = pad + ((M - p[1]) / M) * grid_px
        return float(ix), float(iy)

    # Static canvas: floor light, walls dark (our convention: 0 = wall).
    base = np.full((size, size, 3), 210, dtype=np.uint8)
    for i in range(Mh):
        for j in range(Mw):
            if maze[i, j] == 0:
                row = Mh - 1 - i  # mirror to match the y-flip in to_img
                base[
                    pad + row * cell : pad + (row + 1) * cell, pad + j * cell : pad + (j + 1) * cell
                ] = (50, 50, 50)

    frames = np.empty((T, size, size, 3), dtype=np.uint8)
    arrow_len = max(2.0, cell * 1.2)
    dot_r = max(1, cell // 3)
    fwd_col, ret_col = (80, 120, 220), (240, 150, 40)
    pts = [to_img(p) for p in pos]

    def polyline(draw, lo, hi, color):
        if hi - lo >= 2:
            draw.line(pts[lo:hi], fill=color, width=1)

    for t in range(T):
        img = Image.fromarray(base.copy())
        draw = ImageDraw.Draw(img)

        # Path so far, split into forward/return legs when n_forward is given.
        split = t + 1 if n_forward is None else min(n_forward, t + 1)
        polyline(draw, 0, split, fwd_col)
        if n_forward is not None and t + 1 > n_forward:
            polyline(draw, n_forward - 1, t + 1, ret_col)

        # Agent: heading line + dot.
        cx, cy = to_img(pos[t])
        f = fwd[t]
        draw.line(
            [(cx, cy), (cx + f[0] * arrow_len, cy - f[1] * arrow_len)], fill=(220, 30, 30), width=2
        )
        draw.ellipse(
            [cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r], fill=(255, 220, 30), outline=(0, 0, 0)
        )
        frames[t] = np.array(img)

    return frames
