"""Plan a diverse subgoal tour across the maze's open cells.

Two subgoal policies, differing only in what they aim at next:

``targets``
    Head for the env's goal targets, occasionally detouring to a random open
    cell.

``coverage``
    Head for the nearest cell the route has not been through yet, so the walk
    explores more of the maze on the same frame budget.
"""

import numpy as np

from .grid import bfs_from, cell_of, path_from_tree, plan_path, waypoint_in_cell

TARGETS = "targets"
COVERAGE = "coverage"
POLICIES = (TARGETS, COVERAGE)


def plan_tour(obs, min_cells, rng, temperature=3.0, detour_prob=0.35, jitter=0.3,
              policy=TARGETS):
    """Plan a long, diverse route through the maze along corridor paths.

    Starting from the agent, repeatedly picks a subgoal and walks the BFS
    corridor path to it, until the route spans at least ``min_cells`` cells.
    ``policy`` chooses what the subgoals are (see the module docstring). Driven
    by ``rng`` so the route is reproducible per seed yet varies seed-to-seed.

    Args:
        obs: Current observation dict (provides maze_layout and targets_pos).
        min_cells: Minimum number of cells the returned route should span.
        rng: ``numpy`` Generator for subgoal/path randomness.
        temperature: Subgoal-ordering randomness (cells). ~0 = always the
            nearest candidate; larger spreads probability to farther ones.
        detour_prob: Per-step chance to pick a subgoal uniformly at random --
            among all open cells under ``targets``, among unvisited ones under
            ``coverage`` -- instead of by distance.
        jitter: Max waypoint offset from cell centre (cells), toward open
            neighbours only, so the agent weaves rather than tracing the grid.
        policy: ``'targets'`` or ``'coverage'``.

    Returns:
        A list of waypoints (grid coordinates) following the maze corridors,
        including the agent's own starting cell centre.

    Raises:
        ValueError: If ``policy`` is not one of :data:`POLICIES`.
        RuntimeError: If no subgoal is reachable from the agent's cell.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown tour policy {policy!r}; expected one of {POLICIES}")

    grid = obs["maze_layout"]
    cur = cell_of(obs["agent_pos"])
    open_cells = [(r, c) for r in range(grid.shape[0]) for c in range(grid.shape[1]) if grid[r, c]]
    if policy == COVERAGE:
        step, commit = _coverage_step, _coverage_commit
        state, n_subgoals = _coverage_state(open_cells, cur), len(open_cells)
    else:
        step, commit = _targets_step, _targets_commit
        state, n_subgoals = _targets_state(obs, cur), len(obs["targets_pos"])

    route = [cur]

    # Bound iterations as a safety net against an unreachable subgoal set.
    for _ in range(4 * (min_cells + n_subgoals) + 100):
        if len(route) >= min_cells:
            break

        nxt = step(grid, cur, open_cells, rng, temperature, detour_prob, state)
        if nxt is None:
            break  # nothing reachable left to aim at

        dest, path = nxt
        if path is None or len(path) < 2:
            continue  # this subgoal fizzled; try another from where we are

        route += path[1:]  # drop current cell (already the last in route)
        cur = dest
        commit(state, path)  # only what the route actually took counts as done

    if len(route) < 2:
        raise RuntimeError("No reachable subgoal found from the agent's cell.")

    return [waypoint_in_cell(c, grid, rng, jitter) for c in route]


def _weighted_choice(candidates, distances, rng, temperature):
    """Pick a candidate with probability falling off in its distance."""
    d = np.asarray(distances, dtype=float)
    probs = np.exp(-(d - d.min()) / max(temperature, 1e-3))
    probs /= probs.sum()
    return candidates[int(rng.choice(len(candidates), p=probs))]


def _targets_state(obs, cur):
    """Targets left to visit this lap, refilled when the tour has hit them all."""
    targets = [cell_of(t) for t in obs["targets_pos"]]
    return {"targets": targets, "remaining": [t for t in targets if t != cur]}


def _targets_step(grid, cur, open_cells, rng, temperature, detour_prob, state):
    """Head for a target, or -- with ``detour_prob`` -- wander to a random cell."""
    if not state["remaining"]:
        state["remaining"] = [t for t in state["targets"] if t != cur]

    if rng.random() < detour_prob and open_cells:
        dest = open_cells[rng.integers(len(open_cells))]
        return dest, plan_path(grid, cur, dest, rng)

    # Temperature-weighted choice among remaining targets by path length.
    cand = [(t, plan_path(grid, cur, t, rng)) for t in state["remaining"]]
    cand = [(t, p) for t, p in cand if p is not None and len(p) >= 2]
    if not cand:
        return None

    return _weighted_choice(cand, [len(p) for _, p in cand], rng, temperature)


def _targets_commit(state, path):
    """Tick the reached target off this lap -- including one a detour landed on."""
    dest = path[-1]
    if dest in state["remaining"]:
        state["remaining"].remove(dest)


def _coverage_state(open_cells, cur):
    """Cells the route has not been through yet."""
    return {"unvisited": set(open_cells) - {cur}}


def _coverage_step(grid, cur, open_cells, rng, temperature, detour_prob, state):
    """Head for an unvisited cell, preferring near ones.

    One BFS answers every candidate at once, so this is cheaper than the targets
    policy's path-per-target. Refilling once nothing is unvisited keeps a route
    longer than the maze sweeping evenly rather than settling into a loop.
    """
    if not state["unvisited"]:
        state["unvisited"] = set(open_cells) - {cur}

    dist, prev = bfs_from(grid, cur, rng)
    # Sorted because the draw below indexes it, and set order is not a promise.
    cand = sorted(c for c in state["unvisited"] if c in dist)
    if not cand:
        # Everything reachable is visited: re-sweep it rather than stop short.
        state["unvisited"] = {c for c in dist if c != cur}
        cand = sorted(state["unvisited"])
        if not cand:
            return None  # walled in with nowhere to go

    if rng.random() < detour_prob:
        dest = cand[int(rng.integers(len(cand)))]
    else:
        dest = _weighted_choice(cand, [dist[c] for c in cand], rng, temperature)

    return dest, path_from_tree(prev, dest)


def _coverage_commit(state, path):
    """Every cell the route crossed is done, not just the cell it aimed at."""
    state["unvisited"] -= set(path)
