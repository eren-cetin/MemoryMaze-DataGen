"""Memory Maze environment adapter (dm_env) with a reset/step dict API."""

import numpy as np

from ..config import RenderConfig
from ._bootstrap import maze_mod  # noqa: F401  (import order: dm_control first)
from .builder import builder_for
from .patches import ensure_offscreen_framebuffer, hide_target_objects, scale_wall_blocks
from .pose import _pose_calibration


class MazeEnv:
    """Thin dm_env adapter exposing a reset/step API with dict observations."""

    def __init__(self, size="15x15", seed=None, render=None, min_steps=0):
        """Build the env.

        Args:
            size: Maze size string, e.g. ``'15x15'``. Any odd square works.
            seed: Maze/spawn random seed.
            render: Render config; ``None`` uses the shipped defaults (64px, the
                border drawn and the targets buried), which is what the pose
                calibration wants.
            min_steps: Env steps the caller intends to take, so the episode time
                limit can be sized to outlast them (see :func:`builder_for`).
                Leave at 0 for rollouts shorter than the size's published limit.
        """
        if render is None:
            render = RenderConfig()

        # Global and install-once: once buried in a process the spheres stay
        # buried, so this is a per-run choice rather than a per-env one.
        if not render.show_targets:
            hide_target_objects()  # must precede env build (and its compile)

        self._size = size
        self._resolution = int(render.resolution)
        ensure_offscreen_framebuffer(self._resolution)  # also before the build
        scale_wall_blocks()  # wall-colour regions scale with maze size; 15x15 unchanged
        builder = builder_for(size, min_steps)
        # target_color_in_image paints the current target's colour as a ring on
        # every frame (memory_maze's TargetColorAsBorderWrapper). It encodes the
        # task's "which target now" signal, which this rollout ignores, so it is
        # just occlusion here -- off gives a clean egocentric view.
        self.env = builder(
            global_observables=True,
            seed=seed,
            target_color_in_image=bool(render.show_borders),
            camera_resolution=self._resolution,
        )

    @property
    def resolution(self):
        """Egocentric camera resolution in px (square)."""
        return self._resolution

    def reset(self):
        """Reset the episode and return the initial observation dict."""
        return self.env.reset().observation

    def step(self, action):
        """Step the env with a discrete action; return (obs, done)."""
        ts = self.env.step(int(action))
        return ts.observation, ts.last()

    def step_continuous(self, action):
        """Step with a continuous ``[forward, turn]`` action (both in [-1, 1]).

        Bypasses the discrete action set (the outermost wrapper) to reach the
        walker's continuous controls, so the turn rate can be modulated -- used
        for the smooth, paced 180-degree spin.
        """
        ts = self.env.env.step(np.asarray(action, dtype=np.float64))
        return ts.observation, ts.last()

    def _composer(self):
        """Unwrap the observation wrappers to the dm_control composer Environment."""
        if getattr(self, "_composer_env", None) is None:
            e = self.env
            while hasattr(e, "env"):
                e = e.env

            self._composer_env = e

        return self._composer_env

    def set_agent_pose(self, x, y, yaw):
        """Teleport the walker to cell ``(x, y)`` facing ``yaw`` radians.

        The cell->world position map and the heading->steer map are **calibrated from
        the env's own behaviour** (see :func:`_pose_calibration`) rather than copied
        from memory_maze internals, so this keeps working if those conventions shift
        between versions. Velocities are zeroed so the walker holds the pose.
        """
        phys = self._composer().physics
        cal = _pose_calibration(self._size)
        with phys.reset_context():
            phys.data.qpos[cal["qx"]] = cal["ax"] * x + cal["bx"]
            phys.data.qpos[cal["qy"]] = cal["ay"] * y + cal["by"]
            phys.data.qpos[cal["qsteer"]] = (yaw - cal["hoff"]) * cal["hsign"]
            phys.data.qvel[:] = 0.0

    def render_poses(self, positions, directions, height=None, width=None):
        """Render the egocentric RGB view from arbitrary camera poses.

        Teleports the walker to each ``(x, y)`` cell position facing the heading
        ``(dx, dy)`` and renders its egocentric camera, so views can be produced
        for a trajectory the agent never physically walked -- e.g. a jiggled NVS
        target path. The maze is fixed by the seed; only the walker pose changes
        (see :meth:`set_agent_pose`). The render carries no task-colour border.

        Args:
            positions: ``(T, 2)`` agent ``(x, y)`` in cell units.
            directions: ``(T, 2)`` heading vectors.
            height: Render height (px); defaults to the env's own resolution.
            width: Render width (px); defaults to the env's own resolution.

        Returns:
            ``(T, height, width, 3)`` uint8 egocentric RGB.
        """
        height = self._resolution if height is None else int(height)
        width = self._resolution if width is None else int(width)
        phys = self._composer().physics
        cal = _pose_calibration(self._size)

        positions = np.asarray(positions, dtype=float)
        directions = np.asarray(directions, dtype=float)
        out = np.empty((len(positions), height, width, 3), dtype=np.uint8)
        for i, (p, d) in enumerate(zip(positions, directions)):
            self.set_agent_pose(p[0], p[1], np.arctan2(d[1], d[0]))
            out[i] = phys.render(height=height, width=width, camera_id=cal["cam"])

        return out
