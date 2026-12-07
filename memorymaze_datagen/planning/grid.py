"""Maze-grid utilities: cell math, BFS path planning, and route smoothing."""

from collections import deque

import numpy as np

_NEIGHBORS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def cell_of(pos):
    """Return the integer ``(row, col)`` cell containing a grid position."""
    x, y = pos
    return (int(y), int(x))


def waypoint_in_cell(cell, grid, rng, jitter):
    """Return a random point inside an open cell, offset from its centre.

    The offset is only allowed toward open neighbours, so the waypoint stays
    clear of walls. Off-centre waypoints make the agent weave through rooms and
    junctions instead of running dead-centre parallel to the walls. In a 1-wide
    corridor both perpendicular neighbours are walls, so it stays centred there.

    Args:
        cell: ``(row, col)`` cell, assumed open.
        grid: Occupancy grid (1 = open, 0 = wall).
        rng: ``numpy`` Generator.
        jitter: Max offset from centre (cells); keep < 0.5 to stay in the cell.
    """
    row, col = cell
    h, w = grid.shape
    left = col - 1 >= 0 and grid[row, col - 1]
    right = col + 1 < w and grid[row, col + 1]
    down = row - 1 >= 0 and grid[row - 1, col]
    up = row + 1 < h and grid[row + 1, col]
    dx = rng.uniform(-jitter if left else 0.0, jitter if right else 0.0)
    dy = rng.uniform(-jitter if down else 0.0, jitter if up else 0.0)
    return np.array([col + 0.5 + dx, row + 0.5 + dy])


def bfs_from(grid, start, rng=None, goal=None):
    """Return the BFS tree from ``start``: ``(dist, prev)`` over open cells.

    One traversal answers "how far is every cell" and "how do I get there", which
    is what a coverage sweep needs -- calling :func:`plan_path` per candidate
    would repeat the same search once per goal.

    Args:
        grid: 2D occupancy array where 1 is open and 0 is wall.
        start: Starting ``(row, col)`` cell.
        rng: Optional RNG. When given, neighbour expansion order is shuffled so
            that among equally-short paths (frequent in open rooms) a different
            one is chosen each call -- adds trajectory diversity, still shortest.
        goal: Optional cell to stop expanding at, leaving a partial tree.
            ``goal``'s parent is already final by then, and stopping early keeps
            :func:`plan_path`'s ``rng`` draws, and so its seeded routes, stable.

    Returns:
        ``(dist, prev)`` dicts keyed by reached ``(row, col)`` cell; ``prev``
        maps each cell to its parent (``None`` at ``start``). Both are empty if
        ``start`` is a wall.
    """
    h, w = grid.shape
    if not grid[start]:
        return {}, {}

    dist = {start: 0}
    prev = {start: None}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        if cur == goal:
            break

        r, c = cur
        order = rng.permutation(len(_NEIGHBORS)) if rng is not None else range(len(_NEIGHBORS))
        for k in order:
            dr, dc = _NEIGHBORS[k]
            nxt = (r + dr, c + dc)
            if 0 <= nxt[0] < h and 0 <= nxt[1] < w and grid[nxt] and nxt not in prev:
                prev[nxt] = cur
                dist[nxt] = dist[cur] + 1
                queue.append(nxt)

    return dist, prev


def path_from_tree(prev, goal):
    """Walk a :func:`bfs_from` parent map back from ``goal``; None if unreached."""
    if goal not in prev:
        return None

    path, node = [], goal
    while node is not None:
        path.append(node)
        node = prev[node]

    return path[::-1]


def plan_path(grid, start, goal, rng=None):
    """Return a shortest cell path from start to goal via BFS.

    Args:
        grid: 2D occupancy array where 1 is open and 0 is wall.
        start: Starting ``(row, col)`` cell.
        goal: Goal ``(row, col)`` cell.
        rng: Optional RNG, forwarded to :func:`bfs_from` for path diversity.

    Returns:
        A list of ``(row, col)`` cells from start to goal inclusive, or None
        if the goal is unreachable.
    """
    if not grid[goal]:
        return None

    _, prev = bfs_from(grid, start, rng, goal=goal)
    return path_from_tree(prev, goal)


def cell_coverage(grid, positions):
    """Fraction of the maze's open cells a position track passes through.

    Args:
        grid: Occupancy grid (1 = open, 0 = wall).
        positions: Iterable of ``(x, y)`` points in cell units.

    Returns:
        Distinct open cells touched over total open cells, or 0.0 for an empty
        maze.
    """
    n_open = int(np.count_nonzero(grid))
    if not n_open:
        return 0.0

    h, w = grid.shape
    seen = {
        (int(y), int(x))
        for x, y in np.asarray(positions, dtype=float).reshape(-1, 2)
        if 0 <= int(y) < h and 0 <= int(x) < w and grid[int(y), int(x)]
    }
    return len(seen) / n_open


def line_of_sight(grid, a, b, clearance=0.25, step=0.1):
    """Return True if a straight segment a->b stays in open cells with clearance.

    Samples the segment and checks a small box (``clearance`` cells on each
    axis) around every sample point is open, so the diagonal keeps the ball
    clear of walls rather than clipping a corner.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n = max(1, int(np.linalg.norm(b - a) / step))
    for k in range(n + 1):
        px, py = a + (b - a) * (k / n)
        for dx in (-clearance, 0.0, clearance):
            for dy in (-clearance, 0.0, clearance):
                r, c = int(py + dy), int(px + dx)
                if not (0 <= r < grid.shape[0] and 0 <= c < grid.shape[1] and grid[r, c]):
                    return False

    return True


def smooth_route(route, grid, clearance=0.25):
    """String-pull a waypoint list so the agent cuts straight diagonal lines.

    Keeps only the waypoints needed for clear line-of-sight travel: from an
    anchor, extend as far as a straight segment stays clear, then commit the
    last visible waypoint and re-anchor. Open rooms collapse to diagonal
    shortcuts; tight corridors keep their turns.
    """
    if len(route) <= 2:
        return list(route)

    out = [route[0]]
    anchor = 0
    for j in range(2, len(route)):
        if not line_of_sight(grid, route[anchor], route[j], clearance):
            out.append(route[j - 1])
            anchor = j - 1

    out.append(route[-1])
    return out


def round_route(route, grid, clearance, iters=2, cut=0.3):
    """Chamfer diagonal junctions so the agent flows through them, not pivots.

    Chaikin-style corner cutting: each interior vertex is replaced by two points
    set back ``cut`` of the way along its two edges, rounding the turn over a few
    iterations. A junction is only rounded when the shortcut chord stays clear of
    walls (``line_of_sight``), so sharp corners next to walls are left intact.
    """
    pts = [np.asarray(p, dtype=float) for p in route]
    for _ in range(iters):
        new = [pts[0]]
        for i in range(1, len(pts) - 1):
            a, b, c = pts[i - 1], pts[i], pts[i + 1]
            q, r = b + (a - b) * cut, b + (c - b) * cut
            if line_of_sight(grid, q, r, clearance):
                new += [q, r]
            else:
                new.append(b)

        new.append(pts[-1])
        pts = new

    return pts
