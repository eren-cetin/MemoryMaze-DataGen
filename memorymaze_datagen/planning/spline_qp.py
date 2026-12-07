"""Corridor-constrained cubic B-spline procedural planner (convex QP).

Plans a smooth trajectory that threads the maze by combining a combinatorial
route with a convex quadratic program -- the standard "safe corridor"
decomposition, since wall-avoidance over the whole maze is non-convex:

1. Combinatorial stage: a BFS subgoal tour (:mod:`planning.tour`) gives the
   sequence of cells to pass through -- the safe corridor.
2. Convex stage: fit a cubic B-spline whose control points minimise a smoothness
   (second-difference) objective, subject to passing through procedurally chosen
   anchor cells (linear equalities) and staying inside each cell's box with a
   wall margin on wall-adjacent sides only (linear inequalities). x and y
   separate into two independent QPs solved exactly with OSQP.

The geometry (the fitted curve) is decoupled from the timing: the caller
resamples the returned waypoints and rolls them out to an exact frame count.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np
from scipy.interpolate import BSpline

from .grid import cell_of
from .tour import plan_tour

_DEGREE = 3


def _clamped_uniform_knots(m_ctrl: int) -> np.ndarray:
    """Clamped uniform knot vector for ``m_ctrl`` cubic B-spline control points."""
    n_interior = m_ctrl - _DEGREE - 1
    interior = [(j + 1) / (n_interior + 1) for j in range(max(0, n_interior))]
    return np.array([0.0] * (_DEGREE + 1) + interior + [1.0] * (_DEGREE + 1))


def _corridor_cells(obs, min_cells, rng, temperature, detour_prob, policy):
    """Return the deduplicated cell sequence of a BFS subgoal tour (the corridor)."""
    route = plan_tour(
        obs, min_cells=min_cells, rng=rng,
        temperature=temperature, detour_prob=detour_prob, jitter=0.0, policy=policy,
    )
    cells: list[tuple[int, int]] = []
    for w in route:
        c = cell_of(w)
        if not cells or cells[-1] != c:
            cells.append(c)

    return cells


def _step_boxes(cells, margin):
    """Overlapping cell-pair boxes: one ``(xlo, xhi, ylo, yhi)`` per corridor step.

    Step ``j`` (from ``cells[j]`` to ``cells[j+1]``) is constrained to the bounding
    box of that adjacent cell pair (a 1x2 rectangle) inset by ``margin`` on all
    four sides. Uniform inset keeps the curve off inside (concave) corners at
    turns, while consecutive step boxes overlap on their shared cell's inset
    interior -- so a continuous spline can always pass from one step to the next.
    """
    boxes = []
    for (r0, c0), (r1, c1) in zip(cells[:-1], cells[1:]):
        cmin, cmax = min(c0, c1), max(c0, c1) + 1
        rmin, rmax = min(r0, r1), max(r0, r1) + 1
        boxes.append((cmin + margin, cmax - margin, rmin + margin, rmax - margin))

    return boxes


def _solve_axis(phi, phi_anchor, anchor_vals, lo, hi, d2, soft):
    """Solve one coordinate's QP: min ||D2 c|| s.t. box + (hard|soft) anchors."""
    c = cp.Variable(phi.shape[1])
    obj = cp.sum_squares(d2 @ c)
    cons = [phi @ c >= lo, phi @ c <= hi]
    if soft:
        obj = obj + 50.0 * cp.sum_squares(phi_anchor @ c - anchor_vals)
    else:
        cons.append(phi_anchor @ c == anchor_vals)

    prob = cp.Problem(cp.Minimize(obj), cons)
    prob.solve(solver=cp.OSQP, verbose=False)
    return c.value, prob.status


def plan_spline_qp(
    obs,
    min_cells,
    rng,
    margin=0.3,
    samples_per_cell=3,
    anchor_every=4,
    temperature=3.0,
    detour_prob=0.35,
    policy="targets",
):
    """Plan a smooth corridor-constrained cubic B-spline tour of the maze.

    Args:
        obs: Env observation dict (maze_layout, agent_pos, targets_pos).
        min_cells: Minimum corridor length (cells) of the underlying tour.
        rng: ``numpy`` Generator for the tour's subgoal/route randomness.
        margin: Wall clearance (cells) inset into each corridor-cell box.
        samples_per_cell: Curve samples per corridor cell (denser = smoother out).
        anchor_every: Pass exactly through every k-th corridor cell's centre.
        temperature: Tour subgoal-ordering randomness.
        detour_prob: Tour per-step wander probability.
        policy: Tour subgoal policy -- ``'targets'`` or ``'coverage'``.

    Returns:
        A list of ``[x, y]`` waypoints (cell units) tracing the fitted curve, with
        the leading spawn-cell sample dropped (the rollout prepends the spawn).
    """
    cells = _corridor_cells(obs, min_cells, rng, temperature, detour_prob, policy)
    n = len(cells)
    if n < _DEGREE + 1:
        return [[c + 0.5, r + 0.5] for (r, c) in cells]  # too short for a cubic fit

    boxes = _step_boxes(cells, margin)          # one box per corridor step (n-1 of them)
    n_steps = len(boxes)
    m_ctrl = max(_DEGREE + 1, n)
    knots = _clamped_uniform_knots(m_ctrl)

    # Dense sample params, each mapped to a corridor step by arc-length. Clip off
    # the right endpoint so it stays inside the B-spline base interval [0, 1).
    n_samples = max(m_ctrl + 4, samples_per_cell * n)
    ts = np.clip(np.linspace(0.0, 1.0, n_samples), 0.0, 1.0 - 1e-9)
    step_idx = np.minimum(n_steps - 1, (ts * n_steps).astype(int))
    lo_x = np.array([boxes[k][0] for k in step_idx])
    hi_x = np.array([boxes[k][1] for k in step_idx])
    lo_y = np.array([boxes[k][2] for k in step_idx])
    hi_y = np.array([boxes[k][3] for k in step_idx])

    # Anchors: pass through every anchor_every-th cell centre (plus both ends).
    a_idx = sorted(set(list(range(0, n, max(1, anchor_every))) + [n - 1]))
    a_params = np.clip([k / (n - 1) for k in a_idx], 0.0, 1.0 - 1e-9)
    a_x = np.array([cells[k][1] + 0.5 for k in a_idx])
    a_y = np.array([cells[k][0] + 0.5 for k in a_idx])

    phi = np.asarray(BSpline.design_matrix(ts, knots, _DEGREE).todense())
    phi_a = np.asarray(BSpline.design_matrix(a_params, knots, _DEGREE).todense())
    eye = np.eye(m_ctrl)
    d2 = eye[:-2] - 2 * eye[1:-1] + eye[2:]  # control-point second difference

    def ok(status):
        return status is not None and "optimal" in status

    cx, sx = _solve_axis(phi, phi_a, a_x, lo_x, hi_x, d2, soft=False)
    cy, sy = _solve_axis(phi, phi_a, a_y, lo_y, hi_y, d2, soft=False)
    if not (ok(sx) and ok(sy)) or cx is None or cy is None:
        # Hard anchors + boxes infeasible -> soften the pass-through constraints.
        cx, sx = _solve_axis(phi, phi_a, a_x, lo_x, hi_x, d2, soft=True)
        cy, sy = _solve_axis(phi, phi_a, a_y, lo_y, hi_y, d2, soft=True)
    if cx is None or cy is None:
        return [[cells[k][1] + 0.5, cells[k][0] + 0.5] for k in range(n)]  # fall back

    xs, ys = phi @ cx, phi @ cy
    pts = [[float(x), float(y)] for x, y in zip(xs, ys)]
    return pts[1:]  # drop the spawn-cell sample
