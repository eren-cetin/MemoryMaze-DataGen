"""Forward-route planning shared by the dataset builder and the UI.

Both the offline rollout (:func:`rollout.episode._rollout_once`) and the UI's
``/api/procedural`` endpoint plan a forward route the same way; this is the
single implementation they call so the two never drift apart.
"""

from __future__ import annotations

import numpy as np

from .grid import round_route, smooth_route
from .tour import plan_tour


def plan_route(
    obs,
    min_cells,
    rng,
    method="tour",
    tour_temperature=3.0,
    tour_detour_prob=0.35,
    tour_policy="targets",
    waypoint_jitter=0.3,
    smooth_clearance=0.4,
    round_iters=2,
    qp_margin=0.3,
):
    """Plan a forward route through the maze; ``route[0]`` is the start point.

    ``method='tour'`` runs the BFS subgoal tour then string-pulls the corridors
    into diagonal cuts and rounds the junctions; ``method='spline_qp'`` fits the
    corridor-constrained cubic B-spline (:func:`planning.spline_qp.plan_spline_qp`).
    The spline drops its leading spawn-cell sample, so the true spawn is prepended
    -- the returned route always begins at the agent's start, and callers that want
    only the interior waypoints drop ``route[0]``.

    Args:
        obs: Env observation dict (maze_layout, agent_pos, targets_pos).
        method: ``'tour'`` or ``'spline_qp'``.
        min_cells: Minimum corridor length (cells) of the underlying tour.
        rng: ``numpy`` Generator for the route randomness.
        tour_temperature: Subgoal-ordering randomness (cells).
        tour_detour_prob: Per-step chance to pick a subgoal at random.
        tour_policy: What the tour aims at -- ``'targets'`` or ``'coverage'``
            (sweep unvisited cells); see :mod:`planning.tour`.
        waypoint_jitter: Off-centre waypoint offset (cells); ``tour`` only.
        smooth_clearance: Line-of-sight wall clearance for diagonal cuts (``tour``
            only); ``None`` disables the string-pull/round smoothing.
        round_iters: Junction-rounding passes (``tour`` only).
        qp_margin: Corridor wall clearance (cells); ``spline_qp`` only.

    Returns:
        A list of ``(x, y)`` waypoints (cell units), starting at the agent's spawn.
    """
    if method == "spline_qp":
        from .spline_qp import plan_spline_qp  # local import: pulls in cvxpy only when used

        pts = plan_spline_qp(
            obs, min_cells=min_cells, rng=rng, margin=qp_margin,
            temperature=tour_temperature, detour_prob=tour_detour_prob, policy=tour_policy,
        )
        start = np.asarray(obs["agent_pos"], dtype=float)
        return [start] + [np.asarray(p, dtype=float) for p in pts]

    route = plan_tour(
        obs, min_cells=min_cells, rng=rng,
        temperature=tour_temperature, detour_prob=tour_detour_prob, jitter=waypoint_jitter,
        policy=tour_policy,
    )
    if smooth_clearance is not None:
        grid = np.asarray(obs["maze_layout"])
        route = smooth_route(route, grid, clearance=smooth_clearance)
        if round_iters:
            route = round_route(route, grid, smooth_clearance, iters=round_iters)

    return route
