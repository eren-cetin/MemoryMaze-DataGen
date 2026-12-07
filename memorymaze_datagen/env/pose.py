"""Auto-calibrated mapping from an agent pose to the walker qpos.

Fits the mapping once per maze size (models differ in joint layout and origin)
and caches it, so ``MazeEnv.render_poses`` can teleport the walker to arbitrary
poses without hand-derived offsets.
"""

import numpy as np

from ._bootstrap import maze_mod  # noqa: F401  (import order: dm_control first)

_POSE_CAL: dict = {}


def _find_qposadr(model, substr):
    """Return the qpos address of the first joint whose name contains ``substr``."""
    for j in range(model.njnt):
        if substr in (model.id2name(j, "joint") or ""):
            return int(model.jnt_qposadr[j])

    raise RuntimeError(f"no joint matching {substr!r} in the walker model")


def _find_camera(model, substr):
    """Name of the first camera containing ``substr``."""
    for c in range(model.ncam):
        name = model.id2name(c, "camera") or ""
        if substr in name:
            return name

    raise RuntimeError(f"no camera matching {substr!r} in the walker model")


def _fit_line(x, y):
    """Least-squares slope, intercept for ``y = slope*x + intercept``."""
    slope, intercept = np.linalg.lstsq(np.vstack([x, np.ones_like(x)]).T, y, rcond=None)[0]
    return float(slope), float(intercept)


def _pose_calibration(size):
    """Derive (and cache) the cell<->world and heading<->steer maps for ``size``.

    Rather than copying memory_maze's transform, drive a throwaway env of this
    size along a curved path and observe the correspondence between the public
    ``agent_pos``/``agent_dir`` observables and the walker's own joint state
    (position slides + steer hinge, looked up by name). Fits, per maze size:
      - ``world_x = ax*cell_x + bx`` and ``world_y = ay*cell_y + by`` (the slides
        are world coordinates, so this inverts the observable's transform); and
      - ``agent_dir`` angle ``= hsign*steer + hoff`` (circular), inverted to set
        the steer hinge for a target heading.
    Retries a few maze seeds so the drive covers enough ground for a stable fit.
    """
    # Deferred: maze_env imports this module for render_poses, so importing it at
    # module scope would close the cycle. The fit is per size and cached below.
    from .maze_env import MazeEnv

    if size in _POSE_CAL:
        return _POSE_CAL[size]

    best = None
    for seed in range(4):
        # Default render config on purpose: the fit is resolution-independent,
        # and _POSE_CAL is keyed by size alone.
        env = MazeEnv(size=size, seed=seed)
        obs = env.reset()
        phys = env._composer().physics
        m = phys.model
        qx, qy, qsteer = (_find_qposadr(m, s) for s in ("root_x", "root_y", "steer"))
        cam = _find_camera(m, "egocentric")

        cells, worlds, steers, angs = [], [], [], []

        def record(o):
            cells.append(np.asarray(o["agent_pos"], dtype=float))
            worlds.append(np.array([phys.data.qpos[qx], phys.data.qpos[qy]]))
            steers.append(float(phys.data.qpos[qsteer]))
            d = np.asarray(o["agent_dir"], dtype=float)
            angs.append(float(np.arctan2(d[1], d[0])))

        record(obs)
        for k in range(40):  # forward + swept turn -> a curve covering 2D + headings
            obs, _ = env.step_continuous([-1.0, 0.6 * np.sin(k * 0.4)])
            record(obs)

        cells, worlds = np.array(cells), np.array(worlds)
        coverage = min(np.ptp(cells[:, 0]), np.ptp(cells[:, 1]))
        if best is None or coverage > best[0]:
            best = (coverage, cells, worlds, np.array(steers), np.array(angs), qx, qy, qsteer, cam)

        if coverage > 1.5:  # enough spread in both axes for a solid fit
            break

    _, cells, worlds, steers, angs, qx, qy, qsteer, cam = best
    ax, bx = _fit_line(cells[:, 0], worlds[:, 0])
    ay, by = _fit_line(cells[:, 1], worlds[:, 1])

    # Heading: angs = hsign*steers + hoff (mod 2pi); pick the sign with least residual.
    hsign, hoff = 1.0, 0.0
    best_res = None
    for s in (1.0, -1.0):
        diff = angs - s * steers
        off = float(np.arctan2(np.mean(np.sin(diff)), np.mean(np.cos(diff))))
        res = float(np.mean(np.abs(np.angle(np.exp(1j * (diff - off))))))
        if best_res is None or res < best_res:
            best_res, hsign, hoff = res, s, off

    _POSE_CAL[size] = dict(
        qx=qx,
        qy=qy,
        qsteer=qsteer,
        cam=cam,
        ax=ax,
        bx=bx,
        ay=ay,
        by=by,
        hsign=hsign,
        hoff=hoff,
    )
    return _POSE_CAL[size]
