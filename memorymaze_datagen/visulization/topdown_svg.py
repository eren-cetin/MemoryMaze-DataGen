"""Top-down maze figures as SVG, drawn from what a retrieval episode already stores.

One ``<rect>`` per cell, filled with that cell's own texture colour, so the wall-block
palette and the floor rooms in the figure are the ones the agent actually saw --
``cell_texture`` is the only record of the seed-drawn colours, which are unrecoverable
from the frames. The agent's path can be overlaid as a stroked polyline per leg, each
ending in an arrow head.

Built for vector editors: cells carry stable ids and are grouped by wall/floor and
texture, arrow heads are real paths (editors drop SVG markers), and each fill is the
texture's mean RGB (see :func:`env.textures.texture_rgb`).
"""

from __future__ import annotations

import html
import math

import numpy as np

# Off-palette, so a trajectory never reads as part of the map (white would match the
# faded floor).
LEG_COLORS = {"fwd": "#000000", "turn": "#00e5ff", "bwd": "#ff00ff"}

# The return leg retraces the forward one almost exactly, so it is dashed (dash, gap in
# units of stroke width): drawn solid on top it would hide the forward path completely.
_LEG_DASH = {"bwd": (4.5, 4.0)}

# Forward leg drawn wider so it shows between the return leg's dashes (only when the
# return leg is drawn).
_LEG_WIDTH = {"fwd": 1.5}

_LEG_LABELS = {"fwd": "forward", "turn": "turn in place", "bwd": "return"}

# Legend band under the maze, in cells: padding above and below, and one row per leg.
_LEGEND_PAD, _LEGEND_ROW = 0.45, 1.15

# Marker numerals. Avenir is a licensed font that will not exist on every machine, so the
# family is a fallback list: the editor picks the first it has, and a renderer without any
# Avenir still draws the numbers rather than dropping to an arbitrary default.
_MARKER_FONT = "'Avenir Normal', Avenir, sans-serif"

# Arrow-head geometry, in units of the trajectory stroke width: overall length, half the
# width at the back, and how far forward the notch between the barbs sits.
_HEAD_LEN, _HEAD_HALF, _HEAD_WAIST = 4.2, 2.0, 2.6

# Two-tone fallback for shards without cell_texture; same greys as render.topdown.
_FALLBACK_COLORS = ("#323232", "#d2d2d2")


def _num(v: float) -> str:
    """A coordinate as a short SVG number (2 dp, no trailing zeros)."""
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _cells(episode: dict, border: bool):
    """Drawn cell grid for an episode.

    Returns:
        ``(grid, pad, names, kinds, colors)``; ``grid`` indexes the three parallel
        palette lists, and ``pad`` is the border ring width in cells (1 when the border
        wall is drawn, else 0) that the pose mapping has to offset by.
    """
    meta = episode.get("meta", {})
    tex = episode.get("cell_texture")
    if tex is not None and "textures" in meta:
        palette = meta["textures"]
        colors = ["#%02x%02x%02x" % tuple(c) for c in palette["rgb"]]
        grid = np.asarray(tex) if border else np.asarray(tex)[1:-1, 1:-1]
        return grid, int(border), list(palette["names"]), list(palette["kinds"]), colors

    # No stored palette: fall back to the flat wall/floor map (1 = floor, 0 = wall).
    grid = (np.asarray(episode["maze_layout"]) != 0).astype(np.uint8)
    return grid, 0, ["wall", "floor"], ["wall", "floor"], list(_FALLBACK_COLORS)


def _cell_groups(grid, names, kinds, colors, cell: int, floor_opacity: float) -> list[str]:
    """The ``<g id="floor">`` / ``<g id="walls">`` blocks, one rect per cell."""
    rows, cols = grid.shape
    by_texture: dict[int, list[str]] = {t: [] for t in range(len(names))}
    for i in range(rows):
        for j in range(cols):
            # Row 0 of the grid is the lowest y, so it lands at the bottom of the image
            # once y is flipped for display; ids are numbered from the top row down.
            row = rows - 1 - i
            by_texture[int(grid[i, j])].append(
                f'<rect id="{kinds[int(grid[i, j])]}-r{row:02d}-c{j:02d}" '
                f'x="{j * cell}" y="{row * cell}" width="{cell}" height="{cell}"/>'
            )

    out = []
    for kind, group_id in (("floor", "floor"), ("wall", "walls")):
        # fill-opacity is inherited, so one attribute on the floor group fades every floor
        # cell without touching the per-texture fills the palette groups carry.
        fade = f' fill-opacity="{_num(floor_opacity)}"' if kind == "floor" else ""
        # crispEdges: neighbouring cells share an edge exactly, and anti-aliasing there
        # shows up as hairline seams across the floor.
        block = [f'<g id="{group_id}" shape-rendering="crispEdges"{fade}>']
        for t, name in enumerate(names):
            if kinds[t] != kind or not by_texture[t]:
                continue
            block.append(f'<g id="{kind}-{name}" fill="{colors[t]}">')
            block += [f"  {r}" for r in by_texture[t]]
            block.append("</g>")
        block.append("</g>")
        if len(block) > 2:
            out += block

    return out


def _to_px(x, y, n_rows: int, pad: int, cell: int) -> tuple[float, float]:
    """One agent position in cell units to pixels, flipping y for display."""
    return (x + pad) * cell, (n_rows + pad - y) * cell


def _markers(leg: str, pose: dict, idx, n_rows: int, pad: int, cell: int) -> list[str]:
    """A numbered disc at each sampled frame of one leg, matching the written PNG names."""
    r, font = _num(0.42 * cell), 0.52 * cell
    pos = np.asarray(pose["agent_pos"], dtype=np.float64)
    parts = [f'<g id="samples-{leg}" fill="{LEG_COLORS[leg]}" stroke="none">']
    for ordinal, i in enumerate(idx, start=1):
        cx, cy = _to_px(*pos[i], n_rows, pad, cell)
        # Disc and numeral share a group, so dragging a marker in an editor moves both.
        size = font if ordinal < 10 else font * 0.78  # two digits have to fit the same disc
        parts += [
            f'<g id="sample-{leg}-{ordinal:02d}">',
            f'<circle id="sample-{leg}-{ordinal:02d}-disc" cx="{_num(cx)}" cy="{_num(cy)}" '
            f'r="{r}"/>',
            f'<text id="sample-{leg}-{ordinal:02d}-label" x="{_num(cx)}" '
            f'y="{_num(cy + 0.35 * size)}" fill="#ffffff" text-anchor="middle" '
            f'font-family="{_MARKER_FONT}" font-size="{_num(size)}">{ordinal}</text>',
            "</g>",
        ]

    parts.append("</g>")
    return parts


def _points(pos, n_rows: int, pad: int, cell: int) -> list[tuple[float, float]]:
    """Path points in px, with consecutive duplicates dropped.

    The agent holds still for the stop and spin frames, which would otherwise write
    hundreds of coincident points into the path data.
    """
    pts = []
    for x, y in np.asarray(pos, dtype=np.float64):
        p = _to_px(x, y, n_rows, pad, cell)
        if not pts or abs(p[0] - pts[-1][0]) > 1e-3 or abs(p[1] - pts[-1][1]) > 1e-3:
            pts.append(p)

    return pts


def _trim(pts, back: float) -> list[tuple[float, float]]:
    """The path with every point within ``back`` px of its tip dropped.

    The head occupies that stretch. Moving only the final point back along the heading
    would overshoot the points before it whenever the last steps are shorter than
    ``back`` -- and they routinely are, since the agent decelerates into the end of a
    leg -- drawing a spur that doubles back past the head.
    """
    tip = pts[-1]
    for k in range(len(pts) - 2, -1, -1):
        if math.dist(pts[k], tip) >= back:
            return pts[: k + 1]

    return []


def _heading(line, tip, agent_dir) -> tuple[float, float]:
    """Unit direction from the drawn line's last point to ``tip``.

    Taken from the drawn line rather than the raw path, which makes the head exactly
    parallel to the segment running into it: that segment ends at the notch, which sits
    on this very ray. Reading it off the raw path instead leaves the head visibly askew,
    because a leg's last stored steps can be a hundredth of a pixel of jitter, or an
    overshoot-and-back-up shorter than the head itself.
    """
    if line:
        dx, dy = tip[0] - line[-1][0], tip[1] - line[-1][1]
        norm = math.hypot(dx, dy)
        if norm > 1e-9:
            return dx / norm, dy / norm

    # A leg that never leaves the head's own length (an in-place spin): fall back to the
    # stored heading, negating y for the display flip.
    d = np.asarray(agent_dir, dtype=np.float64)[-1]
    dx, dy = float(d[0]), -float(d[1])
    norm = math.hypot(dx, dy) or 1.0
    return dx / norm, dy / norm


def _arrow(tip, u, width: float) -> tuple[str, tuple[float, float]]:
    """Arrow-head path at ``tip`` pointing along unit vector ``u``, and where the line ends.

    A concave chevron rather than a plain triangle: the return leg is drawn dashed in its
    own colour, and a triangle only 2 stroke-widths across is indistinguishable from one
    more dash. The notched back and the 4x width read as an arrow at figure scale.
    """
    ux, uy = u
    length, half, waist = _HEAD_LEN * width, _HEAD_HALF * width, _HEAD_WAIST * width
    back = (tip[0] - ux * length, tip[1] - uy * length)
    notch = (tip[0] - ux * waist, tip[1] - uy * waist)
    d = " ".join(
        f"{c} {_num(x)} {_num(y)}"
        for c, (x, y) in (
            ("M", tip),
            ("L", (back[0] - uy * half, back[1] + ux * half)),
            ("L", notch),
            ("L", (back[0] + uy * half, back[1] - ux * half)),
        )
    )
    # The line stops at the notch so its round cap sits inside the chevron.
    return f"{d} Z", notch


def _leg_width(leg: str, width: float, overlap: bool) -> float:
    """Stroke width for one leg; see :data:`_LEG_WIDTH` for why ``overlap`` gates it."""
    return width * (_LEG_WIDTH.get(leg, 1.0) if overlap else 1.0)


def _leg_group(leg, pose, n_rows, pad, cell, width, start_dot: bool) -> list[str]:
    """One leg's ``<g>``: the polyline, the arrow head at its end, and maybe a start dot.

    ``width`` is the final stroke width, already through :func:`_leg_width`.
    """
    pts = _points(pose["agent_pos"], n_rows, pad, cell)
    color = LEG_COLORS[leg]
    line = _trim(pts, _HEAD_WAIST * width)
    u = _heading(line, pts[-1], pose["agent_dir"])
    arrow, notch = _arrow(pts[-1], u, width)
    line = line + [notch]

    d = " ".join(f"{'M' if k == 0 else 'L'} {_num(x)} {_num(y)}" for k, (x, y) in enumerate(line))
    dash = _LEG_DASH.get(leg)
    dash_attr = (
        f'stroke-dasharray="{_num(dash[0] * width)} {_num(dash[1] * width)}" ' if dash else ""
    )

    out = [
        f'<g id="trajectory-{leg}" fill="{color}" stroke="{color}">',
        f'<path id="trajectory-{leg}-line" fill="none" stroke-width="{_num(width)}" '
        f'stroke-linecap="round" stroke-linejoin="round" {dash_attr}d="{d}"/>',
        f'<path id="trajectory-{leg}-arrow" stroke="none" d="{arrow}"/>',
    ]
    if start_dot:
        out.append(
            f'<circle id="trajectory-{leg}-start" cx="{_num(pts[0][0])}" '
            f'cy="{_num(pts[0][1])}" r="{_num(width * 0.9)}" stroke="none"/>'
        )

    out.append("</g>")
    return out


def _legend_height(legs, cell: int) -> int:
    """Pixel height of the legend band: one stacked row per drawn leg, plus padding."""
    return round((2 * _LEGEND_PAD + _LEGEND_ROW * len(legs)) * cell)


def _legend(legs, top: float, cell: int, width: float, overlap: bool) -> list[str]:
    """A legend band below the maze: one stacked row per leg, in the order legs are drawn.

    Each row is a sample line carrying the same stroke, dash and head as the leg it
    stands for -- built from the same helpers -- so restyling a leg keeps its key in step.
    """
    font = 0.7 * cell
    parts = ['<g id="legend">']
    for k, leg in enumerate(legs):
        w = _leg_width(leg, width, overlap)
        row = top + (_LEGEND_PAD + _LEGEND_ROW * (k + 0.5)) * cell
        tip = (3.6 * cell, row)
        arrow, notch = _arrow(tip, (1.0, 0.0), w)
        dash = _LEG_DASH.get(leg)
        dash_attr = f'stroke-dasharray="{_num(dash[0] * w)} {_num(dash[1] * w)}" ' if dash else ""
        parts += [
            f'<g id="legend-{leg}" fill="{LEG_COLORS[leg]}" stroke="{LEG_COLORS[leg]}">',
            f'<path id="legend-{leg}-line" fill="none" stroke-width="{_num(w)}" '
            f'stroke-linecap="round" {dash_attr}'
            f'd="M {_num(0.6 * cell)} {_num(row)} L {_num(notch[0])} {_num(row)}"/>',
            f'<path id="legend-{leg}-arrow" stroke="none" d="{arrow}"/>',
            f'<text id="legend-{leg}-label" x="{_num(tip[0] + 0.5 * cell)}" '
            f'y="{_num(row + 0.35 * font)}" stroke="none" font-family="sans-serif" '
            f'font-size="{_num(font)}">{_LEG_LABELS[leg]}</text>',
            "</g>",
        ]

    parts.append("</g>")
    return parts


def topdown_svg(
    episode: dict,
    cell: int = 24,
    legs=("fwd", "bwd"),
    border: bool = True,
    line_width: float = 0.18,
    floor_opacity: float = 0.5,
    legend: bool = True,
    samples: dict | None = None,
) -> str:
    """Render one episode as a top-down SVG figure.

    Args:
        episode: An episode dict from :func:`visulization.episodes.iter_episodes`.
        cell: Pixel side length of one maze cell.
        legs: Legs to draw the trajectory for, in draw order; empty draws the maze alone.
        border: Draw the border wall ring, which only ``cell_texture`` records.
        line_width: Trajectory stroke width, in cell units.
        floor_opacity: Fill opacity of the floor cells; the walls stay fully opaque, so
            the wall-colour blocks carry the figure and the trajectory reads over the floor.
        legend: Add a key for the drawn legs in a band below the maze.
        samples: Frame indices per leg (from :func:`visulization.frames.sample_indices`)
            to mark on the map, so each written first-person PNG can be placed. Markers
            follow the path, and the PNG names number them in that same order.

    Returns:
        The SVG document as a string.
    """
    grid, pad, names, kinds, colors = _cells(episode, border)
    rows, cols = grid.shape
    n_rows = rows - 2 * pad  # maze_layout rows, which the agent's y is measured against
    maze_px = rows * cell
    # A forward-only episode (a hand-authored one) has n_turn = n_return = 0, so its
    # turn/bwd legs carry no frames. Settle which legs are actually drawn up front: the
    # legend keys only those, and it must not reserve a band row for a leg that is absent.
    drawn = [leg for leg in legs if len(episode.get(leg, {}).get("agent_pos", ())) > 1]
    show_legend = bool(legend and drawn)
    width_px = cols * cell
    height_px = maze_px + (_legend_height(drawn, cell) if show_legend else 0)

    meta = episode.get("meta", {})
    title = f"{episode['key']} (seed {meta.get('seed', '?')})"
    desc = (
        f"{n_rows}x{cols - 2 * pad} memory maze, "
        f"{meta.get('n_forward', '?')}+{meta.get('n_turn', '?')}+{meta.get('n_return', '?')} "
        f"frames, forward cell coverage {meta.get('forward_cell_coverage', '?')}"
    )

    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" height="{height_px}" '
        f'viewBox="0 0 {width_px} {height_px}">',
        f"<title>{html.escape(title)}</title>",
        f"<desc>{html.escape(desc)}</desc>",
        '<g id="maze">',
        *_cell_groups(grid, names, kinds, colors, cell, floor_opacity),
        "</g>",
    ]

    # Only widen the forward leg when the dashed return is there to draw over it.
    overlap = "bwd" in drawn
    if drawn:
        parts.append('<g id="trajectory">')
        for k, leg in enumerate(drawn):
            # Only the first leg gets a start dot: each later leg begins exactly where the
            # previous one ended, so its dot would land on that leg's arrow head and hide it.
            parts += _leg_group(
                leg, episode[leg], n_rows, pad, cell,
                _leg_width(leg, line_width * cell, overlap), start_dot=k == 0,
            )
        parts.append("</g>")

    if samples:
        # After the trajectory, so a marker is never buried under the line it sits on.
        parts.append('<g id="samples">')
        for leg in legs:
            if samples.get(leg):
                parts += _markers(leg, episode[leg], samples[leg], n_rows, pad, cell)
        parts.append("</g>")

    if show_legend:
        parts += _legend(drawn, maze_px, cell, line_width * cell, overlap)

    parts.append("</svg>")
    return "\n".join(parts) + "\n"
