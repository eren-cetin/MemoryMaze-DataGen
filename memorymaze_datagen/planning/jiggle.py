"""Analytical Fourier-sine jiggle of a trajectory (Python twin of the UI jiggle).

Displaces a sequence of ``(x, y)`` points along the local normal by a smooth
Fourier-sine field ``m(t) = sum_{k=1..K} a_k sin(k*pi*t)`` over normalised
arc-length ``t`` (``a_k`` random). It is smooth by construction and vanishes at
``t = 0, 1``, so the endpoints stay pinned; order ``K`` (number of sine modes) is
the degrees-of-freedom / frequency dial. Each interior point is placed with a
feasibility back-off -- the offset shrinks along the same normal until both
incident segments clear the walls (:func:`grid.line_of_sight`) and no nearby
self-intersection is introduced. Used to make a second, slightly different camera
trajectory along the same route (for the NVS dataset).
"""

from __future__ import annotations

import numpy as np

from .grid import line_of_sight


def _segs_cross(a, b, c, d):
    """True iff segments ``a-b`` and ``c-d`` properly cross (touch/collinear -> False)."""

    def orient(p, q, r):
        return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    return orient(a, b, c) != orient(a, b, d) and orient(c, d, a) != orient(c, d, b)


def _creates_local_crossing(pts, i, cand, window):
    """Would moving ``pts[i]`` to ``cand`` cross a segment within +/- ``window`` nodes?

    Segment ``s`` joins ``pts[s-1] -> pts[s]``; the two segments incident to node
    ``i`` become ``(pts[i-1], cand)`` and ``(cand, pts[i+1])``. Segments that share
    an endpoint with those (adjacent) are skipped -- they legitimately meet.
    """
    n = len(pts)
    a0 = pts[i - 1]
    has_b = i < n - 1
    b1 = pts[i + 1] if has_b else None
    for s in range(max(1, i - window), min(n - 1, i + window + 1) + 1):
        p, q = pts[s - 1], pts[s]
        if s not in (i - 1, i, i + 1) and _segs_cross(a0, cand, p, q):
            return True
        if has_b and s not in (i, i + 1, i + 2) and _segs_cross(cand, b1, p, q):
            return True

    return False


def jiggle_route(points, grid, rng, cfg):
    """Return ``points`` perturbed along its (smoothed) normal by a Fourier-sine field.

    Built for dense per-frame trajectories, so the offset stays temporally continuous:
    its direction comes from a windowed tangent (frozen through near-stationary spans
    such as an in-place spin), and the per-frame feasibility scale is slew-rate limited
    so it cannot collapse and recover on isolated frames near walls.

    Args:
        points: Ordered ``(x, y)`` points in cell units.
        grid: Maze occupancy (1 = floor, 0 = wall) for the clearance test.
        rng: ``numpy`` Generator for the random mode coefficients.
        cfg: :class:`config.JiggleConfig` -- the offset field (``order``,
            ``amplitude``), the feasibility limits (``clearance``,
            ``self_int_window``, ``smooth_window``, ``slew``).

    Returns:
        A new list of ``(x, y)`` points (endpoints unchanged), smooth in space and
        time, wall-clear, and free of local self-intersections.
    """
    order = cfg.order
    amplitude = cfg.amplitude
    clearance = cfg.clearance
    self_int_window = cfg.self_int_window
    smooth_window = cfg.smooth_window
    slew = cfg.slew

    pts = np.asarray([np.asarray(p, dtype=float) for p in points])
    n = len(pts)
    if n < 3:
        return [p.copy() for p in pts]

    # Normalised arc-length t in [0, 1].
    t = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    t /= t[-1] or 1.0

    # Random sine series -> signed lateral magnitude, normalised to `amplitude`;
    # vanishes at the endpoints so they stay pinned.
    a = rng.uniform(-1.0, 1.0, size=order)
    modes = np.arange(1, order + 1)
    m = np.array([float(np.sum(a * np.sin(modes * np.pi * ti))) for ti in t])
    m *= amplitude / (float(np.max(np.abs(m))) or 1e-6)

    # Stable unit normal from a windowed tangent; freeze it through near-stationary
    # spans (e.g. the in-place spin) where the tangent is just noise.
    normals = np.zeros((n, 2))
    last = None
    for i in range(n):
        lo, hi = max(0, i - smooth_window), min(n - 1, i + smooth_window)
        tan = pts[hi] - pts[lo]
        length = float(np.hypot(tan[0], tan[1]))
        if length > 1e-3:
            cand = np.array([-tan[1] / length, tan[0] / length])
            # Keep the offset on a consistent side across a direction reversal (the
            # there-and-back turnaround flips the tangent ~180 deg, which would
            # otherwise flip the normal and swing the target to the opposite wall).
            if last is not None and float(cand @ last) < 0.0:
                cand = -cand

            last = cand

        if last is not None:
            normals[i] = last

    # Backfill any leading stationary frames with the first valid normal.
    valid = np.flatnonzero(np.any(normals != 0.0, axis=1))
    if len(valid):
        normals[: valid[0]] = normals[valid[0]]

    offs = normals * m[:, None]

    # Per-frame max feasible scale in [0, 1] (wall clearance + no local crossing).
    pts_list = [p for p in pts]
    raw = np.zeros(n)
    for i in range(1, n - 1):
        f = 1.0
        while f > 0.05:  # shrink along the same normal until feasible
            cand = pts[i] + offs[i] * f
            if (
                line_of_sight(grid, pts[i - 1], cand, clearance)
                and line_of_sight(grid, cand, pts[i + 1], clearance)
                and not _creates_local_crossing(pts_list, i, cand, self_int_window)
            ):
                raw[i] = f
                break

            f *= 0.6

    # Slew-limit the scale (forward then backward) so it varies smoothly and never
    # exceeds the per-frame feasibility -- removing isolated collapse/recover jumps.
    s = raw.copy()
    for i in range(1, n):
        s[i] = min(s[i], s[i - 1] + slew)

    for i in range(n - 2, -1, -1):
        s[i] = min(s[i], s[i + 1] + slew)

    out = pts + offs * s[:, None]
    return [out[i].copy() for i in range(n)]


def tangent_headings(points):
    """Unit tangent (heading) at each point via central differences."""
    pts = [np.asarray(p, dtype=float) for p in points]
    n = len(pts)
    dirs = []
    for i in range(n):
        v = pts[min(n - 1, i + 1)] - pts[max(0, i - 1)]
        dirs.append(v / (float(np.hypot(v[0], v[1])) or 1.0))

    return dirs


def heading_jitter(n, rng, order=2, max_rad=0.35):
    """Return a smooth, centred per-frame yaw offset (radians) for a distinct NVS view.

    Rotating the look direction is unconstrained by corridor walls, so it is the
    realistic lever for a different target viewpoint. The signal is a low-order random
    Fourier series over the frame index -- oscillating modes only (no constant term),
    then mean-subtracted -- so the gaze wanders symmetrically about the direction of
    travel (roughly ``-max_rad .. +max_rad``) instead of sitting to one side.

    Args:
        n: Number of frames.
        rng: ``numpy`` Generator for the random coefficients/phases.
        order: Number of oscillating sine modes.
        max_rad: Peak absolute yaw offset (radians).

    Returns:
        ``(n,)`` array of yaw offsets in radians, centred on 0 and scaled so
        ``max|offset| = max_rad``.
    """
    if n <= 0:
        return np.zeros(0)

    t = np.linspace(0.0, 1.0, n)
    modes = np.arange(1, order + 1)
    a = rng.uniform(-1.0, 1.0, size=order)
    phase = rng.uniform(0.0, 2 * np.pi, size=order)
    sig = sum(a[k] * np.sin(modes[k] * 2 * np.pi * t + phase[k]) for k in range(order))
    sig = sig - sig.mean()  # centre on the direction of travel -> symmetric +/- wander
    peak = float(np.max(np.abs(sig))) or 1.0
    return sig * (max_rad / peak)


def rotate_headings(dirs, angles):
    """Rotate each 2D heading vector by its per-frame ``angle`` (radians)."""
    dirs = np.asarray(dirs, dtype=float)
    angles = np.asarray(angles, dtype=float)
    c, s = np.cos(angles), np.sin(angles)
    x, y = dirs[:, 0], dirs[:, 1]
    out = np.stack([c * x - s * y, s * x + c * y], axis=1)
    return out / np.clip(np.linalg.norm(out, axis=1, keepdims=True), 1e-8, None)
