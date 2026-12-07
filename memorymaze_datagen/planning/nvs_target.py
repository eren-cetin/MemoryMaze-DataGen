"""Per-frame hard-target sampling for NVS pairs.

For each context frame this searches camera poses for the most *challenging* target
view that still satisfies two hard constraints:

1. **Feasible** -- the camera is on floor and clears the maze walls, so the frame
   renders cleanly.
2. **Synthesizable** -- its visible footprint (the maze cells inside the FOV cone and
   line-of-sight) overlaps enough with at least one *recent* context frame, so the
   view can be reconstructed from history.

Among feasible, synthesizable candidates the target is sampled toward the hardest (most
distant pose). A small optional continuity weight keeps the target from teleporting
every frame; set it to 0 for fully independent views.

Visibility is a cheap fan raycast on the maze grid (no rendering), so the search runs
offline per episode. Headings are unconstrained -- the target may look any direction as
long as the overlap floor holds -- so unlike the jiggle target this produces genuinely
novel viewpoints, not a forward-looking near-copy.
"""

from __future__ import annotations

import numpy as np

from .grid import line_of_sight


def _visible_mask(grid, pos, heading, fov, max_range, n_rays, step):
    """Flat bool mask of maze cells visible from ``pos`` looking ``heading`` (FOV cone).

    Casts ``n_rays`` across the field of view; each ray marks the floor cells it
    crosses and the first wall cell it hits (the surface seen), then stops.
    """
    h, w = grid.shape
    base = float(np.arctan2(heading[1], heading[0]))
    angs = base + np.linspace(-fov / 2.0, fov / 2.0, n_rays)  # (R,)
    ranges = np.arange(0.0, max_range + step, step)  # (S,)
    xs = pos[0] + np.cos(angs)[:, None] * ranges[None, :]  # (R, S)
    ys = pos[1] + np.sin(angs)[:, None] * ranges[None, :]
    cj = np.floor(xs).astype(int)
    ci = np.floor(ys).astype(int)
    inb = (ci >= 0) & (ci < h) & (cj >= 0) & (cj < w)
    cic = np.clip(ci, 0, h - 1)
    cjc = np.clip(cj, 0, w - 1)
    wall = (grid[cic, cjc] == 0) | ~inb  # (R, S) blocked here
    # First blocked step per ray; the ray is visible up to and including it.
    first = np.where(wall.any(1), wall.argmax(1), ranges.size - 1)
    visible = (np.arange(ranges.size)[None, :] <= first[:, None]) & inb  # (R, S)
    flat = (cic * w + cjc)[visible]
    mask = np.zeros(h * w, dtype=bool)
    mask[flat] = True
    return mask


def _c2w(pos, heading):
    """4x4 camera-to-world from a floor position ``(x, y)`` and heading ``(dx, dy)``.

    The camera height is fixed here, so the rotation is a pure yaw about world-up; that
    is all the pose-distance measure needs to capture the look-direction change.
    """
    yaw = float(np.arctan2(heading[1], heading[0]))
    c, s = np.cos(yaw), np.sin(yaw)
    m = np.eye(4)
    m[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    m[0, 3], m[1, 3] = float(pos[0]), float(pos[1])
    return m


def pose_distance(ref, meas):
    """Translation + rotation pose distance between camera-to-world pose sets.

    NumPy port of the DeepVideoMVS measure (batched): the relative pose ``ref^-1 @ meas``
    gives a rotation distance ``sqrt(2(1 - trace(R)/3))`` and a translation distance
    ``||t||``; ``combined = sqrt(t^2 + R^2)``.

    Args:
        ref: ``(R, 4, 4)`` reference camera-to-world poses.
        meas: ``(V, 4, 4)`` measurement camera-to-world poses.

    Returns:
        ``(combined, R_measure, t_measure)``, each ``(R, V)``.
    """
    rel = np.linalg.inv(ref)[:, None] @ meas[None]  # (R, V, 4, 4)
    rot = rel[..., :3, :3]
    t = rel[..., :3, 3]
    trace = np.minimum(np.trace(rot, axis1=-2, axis2=-1), 3.0)
    r_measure = np.sqrt(np.maximum(2.0 * (1.0 - trace / 3.0), 0.0))
    t_measure = np.linalg.norm(t, axis=-1)
    combined = np.sqrt(t_measure**2 + r_measure**2)
    return combined, r_measure, t_measure


def sample_hard_targets(grid, ctxt_pos, ctxt_dir, rng, cfg):
    """Return ``(tgt_pos, tgt_dir)`` -- a per-frame feasible+synthesizable target view.

    A single difficulty in ``[difficulty_low, difficulty_high]`` is drawn per call and
    held for the whole trajectory: it scales the search budget (candidate radius and
    off-heading yaw range), so a pair has a coherent hardness and different pairs span a
    wide spread. Each frame samples toward the hardest feasible + synthesizable candidate
    within that budget, weighted by the ``combined_measure`` (translation + rotation pose
    distance from the context).

    Args:
        grid: Maze occupancy ``(H, W)`` (1 = floor, 0 = wall).
        ctxt_pos: ``(T, 2)`` context ``(x, y)`` positions in cells.
        ctxt_dir: ``(T, 2)`` context heading vectors.
        rng: ``numpy`` Generator for candidate sampling.
        cfg: :class:`config.HardTargetConfig` -- the search budget (``n_pos``,
            ``n_yaw``, ``radius``), the visibility model (``fov_deg``,
            ``max_range``, ``n_rays``, ``ray_step``, ``clearance``), and the
            difficulty band (``difficulty_low``/``_high``, ``sample_temperature``,
            ``overlap_thresh``, ``hist_window``, ``continuity``).

    Returns:
        ``(tgt_pos, tgt_dir)`` float arrays shaped like the context.
    """
    fov_deg = cfg.fov_deg
    max_range = cfg.max_range
    n_rays = cfg.n_rays
    ray_step = cfg.ray_step
    clearance = cfg.clearance
    radius = cfg.radius
    n_pos = cfg.n_pos
    n_yaw = cfg.n_yaw
    overlap_thresh = cfg.overlap_thresh
    hist_window = cfg.hist_window
    continuity = cfg.continuity
    sample_temperature = cfg.sample_temperature
    difficulty_low = cfg.difficulty_low
    difficulty_high = cfg.difficulty_high

    difficulty = float(rng.uniform(difficulty_low, difficulty_high))
    grid = np.asarray(grid)
    ctxt_pos = np.asarray(ctxt_pos, dtype=float)
    ctxt_dir = np.asarray(ctxt_dir, dtype=float)
    n = len(ctxt_pos)
    fov = np.radians(fov_deg)

    def vis(p, d):
        return _visible_mask(grid, p, d, fov, max_range, n_rays, ray_step)

    ctxt_mask = np.stack([vis(ctxt_pos[j], ctxt_dir[j]) for j in range(n)])

    # Difficulty scales the search radius and yaw range: an easy pair only looks at
    # nearby, forward-ish poses, a hard pair at distant, freely rotated ones.
    r_max = difficulty * radius
    yaw_max = difficulty * np.pi

    out_pos = ctxt_pos.copy()
    out_dir = ctxt_dir.copy()
    prev = ctxt_pos[0]
    for t in range(n):
        hist = ctxt_mask[max(0, t - hist_window) : t + 1]  # (Hh, HW)
        byaw = float(np.arctan2(ctxt_dir[t][1], ctxt_dir[t][0]))

        # Candidates within the difficulty budget: the context pose (always valid) plus
        # feasible positions in a disk of radius r_max, each with headings offset from the
        # context by up to +/- yaw_max.
        cand = [(ctxt_pos[t], ctxt_dir[t])]
        rr = r_max * rng.uniform(0.0, 1.0, n_pos)
        aa = rng.uniform(0.0, 2 * np.pi, n_pos)
        for k in range(n_pos):
            p = ctxt_pos[t] + np.array([rr[k] * np.cos(aa[k]), rr[k] * np.sin(aa[k])])
            if not line_of_sight(grid, p, p, clearance):
                continue

            for yaw in byaw + rng.uniform(-yaw_max, yaw_max, n_yaw):
                cand.append((p, np.array([np.cos(yaw), np.sin(yaw)])))

        # Keep only feasible + synthesizable candidates (visible footprint overlaps a
        # recent context frame). The context pose always qualifies (self-overlap 1.0).
        valid = []
        for p, d in cand:
            m = vis(p, d)
            inter = np.count_nonzero(hist & m, axis=1)
            union = np.count_nonzero(hist | m, axis=1)
            if float(np.max(inter / np.maximum(union, 1))) >= overlap_thresh:
                valid.append((p, d))

        # Sample toward the hardest synthesizable candidate within the budget, weighted
        # by the pose distance from the context; continuity biases toward the last target.
        ref = _c2w(ctxt_pos[t], ctxt_dir[t])[None]
        meas = np.stack([_c2w(p, d) for p, d in valid])
        combined = pose_distance(ref, meas)[0][0]  # (V,)
        dprev = np.array([float(np.hypot(*(p - prev))) for p, d in valid])
        logits = (combined - continuity * dprev) / max(sample_temperature, 1e-6)
        weights = np.exp(logits - logits.max())
        weights /= weights.sum()
        p, d = valid[int(rng.choice(len(valid), p=weights))]

        out_pos[t] = p
        out_dir[t] = d
        prev = p

    return out_pos, out_dir
