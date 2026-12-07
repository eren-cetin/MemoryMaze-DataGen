"""Configuration schemas -- the single source of truth for every tunable knob.

Each dataclass here carries the canonical default for its group. The YAML files
under ``configs/`` hold only what a run overrides, and :func:`merge` layers one
onto the other, so a knob is declared in exactly one place.

The dataclasses are deliberately not frozen: OmegaConf maps a frozen dataclass to
a read-only node, which makes ``merge`` raise instead of applying overrides.

Typical use at an entrypoint::

    render = merge(RenderConfig, cfg.render)
    ep = rollout_episode(seed, merge(TrajectoryConfig, cfg.trajectory), render)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from omegaconf import DictConfig, OmegaConf

from .render.camera import (
    CAMERA_PITCH_DEG,
    DATASET_FORWARD_OFFSET_CELLS,
    EYE_HEIGHT_CELLS,
    FOV_VERTICAL_DEG,
    WALL_HEIGHT_CELLS,
)


@dataclass
class CameraConfig:
    """The Memory Maze egocentric camera, as read off the walker model.

    Defaults come from ``render/camera.py``, which derives each one from
    ``jumping_ball_with_head.xml`` and explains it. Lengths are in maze cells.
    """

    fov_vertical_deg: float = FOV_VERTICAL_DEG
    eye_height: float = EYE_HEIGHT_CELLS
    wall_height: float = WALL_HEIGHT_CELLS
    pitch_deg: float = CAMERA_PITCH_DEG
    # 0.0 matches the released dataset; see render/camera.py.
    forward_offset: float = DATASET_FORWARD_OFFSET_CELLS


@dataclass
class DepthConfig:
    """Raycast settings for the ground-truth depth maps."""

    max_depth: float = 30.0
    # Exact grid traversal (render/grid_dda.py); False uses the fixed-step marcher.
    exact: bool = True
    march_step: float = 0.04
    # None derives the ring from resolution + show_borders, which is what the
    # rollouts want. Set an int only to re-mask a dataset rendered elsewhere.
    border_px: Optional[int] = None
    device: Optional[str] = None  # None = cuda if available else cpu


@dataclass
class VisibilityConfig:
    """The forward-leg "seen" mask (``render/visibility.py``).

    ``enabled`` drives both computing the mask and storing it in the shards. Nothing
    to tune: occlusion is settled by walking the maze grid, which is exact.
    """

    enabled: bool = False
    # Reference frames are processed in chunks of this many (frame, point) pairs,
    # which is what bounds peak memory.
    chunk_elems: int = 4_000_000
    device: Optional[str] = None  # None = follow depth.device


@dataclass
class VideoConfig:
    """Journey-video composition and MP4 writing.

    Only the knobs that runs actually vary. The triptych panel side stays a
    module constant in ``render/video.py`` -- it is a layout detail, not a knob.
    """

    fps: int = 20
    depth_vis_max: float = 8.0  # depth colorization far-clip (cells)


@dataclass
class RenderConfig:
    """Everything about how frames are produced, from camera to MP4."""

    # Egocentric camera side in px (square); drives the RGB render and the depth
    # raycast together. 64 is memory_maze's own default.
    resolution: int = 64
    # memory_maze paints the current target's colour as a ring on every RGB
    # frame. This rollout ignores the task, so the ring is pure occlusion --
    # off also stops depth blanking the matching ring.
    show_borders: bool = True
    # The goal spheres only drive the task reward, which this rollout ignores,
    # so they are sunk below the floor. Showing them also restores the per-substep
    # contact rescan they need, which dominates frame time (see env/patches.py).
    show_targets: bool = False
    camera: CameraConfig = field(default_factory=CameraConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    visibility: VisibilityConfig = field(default_factory=VisibilityConfig)
    video: VideoConfig = field(default_factory=VideoConfig)


@dataclass
class TrajectoryConfig:
    """Where the agent goes and how it drives -- the rollout hyperparameters.

    Kept flat on purpose: ``trajectory.turn_thresh`` is the override path used by
    ``scripts/tune_hyperparams.sh`` and the README examples.
    """

    size: str = "15x15"

    # Exact episode structure (frames): forward N | rotation K | reverse M.
    n_forward: int = 101
    n_turn: int = 21
    n_return: int = 101

    # Forward-route planner: 'tour' (BFS subgoal tour + diagonal string-pull) or
    # 'spline_qp' (corridor-constrained cubic B-spline). The reverse leg
    # retraces the walked forward positions either way.
    method: str = "tour"
    qp_margin: float = 0.2  # spline_qp only: corridor wall clearance (cells)

    # Corner / motion shaping.
    advance_radius: float = 0.5
    turn_thresh: float = 1.0  # heading error (rad) above which it pivots in place
    smooth_clearance: Optional[float] = 0.4  # None disables diagonal cuts
    round_iters: int = 2

    # Route diversity. 'coverage' sweeps cells it has not walked yet; 'targets'
    # tours the goal spheres.
    tour_policy: str = "targets"
    tour_temperature: float = 3.0
    tour_detour_prob: float = 0.35
    waypoint_jitter: float = 0.3

    # Low-level following.
    capture_radius: float = 0.25
    waypoint_budget: int = 30
    turn_sign: int = 1
    unwedge: bool = True

    max_stuck_retries: int = 2


@dataclass
class HardTargetConfig:
    """Per-frame hardest feasible+synthesizable NVS target (`nvs_method=hard`)."""

    method: str = "hard"
    fov_deg: float = 90.0  # camera FOV for the visibility footprint
    max_range: float = 8.0  # raycast reach (cells)
    n_rays: int = 24
    ray_step: float = 0.2
    clearance: float = 0.3  # wall margin the target camera must keep (cells)
    radius: float = 2.0  # max target displacement from the context position (cells)
    n_pos: int = 28  # candidate positions searched per frame
    n_yaw: int = 8  # candidate headings per feasible position
    overlap_thresh: float = 0.35  # min Jaccard overlap with a history frame
    hist_window: int = 40  # recent context frames that count as "history"
    continuity: float = 0.3  # soft penalty on target motion between frames
    sample_temperature: float = 0.4  # softmax over pose distance; low = hardest
    difficulty_low: float = 0.1  # 0 = target ~ context (easy), 1 = full budget
    difficulty_high: float = 0.5


@dataclass
class JiggleConfig:
    """Lateral perturbation of the context path (`nvs_method=jiggle`)."""

    method: str = "jiggle"
    order: int = 5  # Fourier order of the lateral offset field
    amplitude: float = 0.6  # peak lateral offset (cells) before the feasibility scale
    clearance: float = 0.3  # wall margin the jiggled path must keep (cells)
    self_int_window: int = 4
    smooth_window: int = 4
    slew: float = 0.15
    yaw: float = 0.349  # peak gaze wander (rad); 0 disables it
    yaw_order: int = 2


NVS_METHOD_SCHEMAS = {"hard": HardTargetConfig, "jiggle": JiggleConfig}


def merge(schema: type, node: Any = None) -> DictConfig:
    """Layer a config node onto its schema, validating keys and types.

    Args:
        schema: One of the dataclasses in this module.
        node: Overrides -- a DictConfig, a plain dict, or None for the defaults.

    Returns:
        A DictConfig backed by ``schema``, so attribute access works and any
        later write is type-checked too.

    Raises:
        ConfigKeyError: A key in ``node`` is not declared on ``schema``. This is
            the check that turns a YAML typo into a named error at startup
            instead of a TypeError inside a spawned worker.
        ValidationError: A value in ``node`` has the wrong type.
    """
    base = OmegaConf.structured(schema)
    if node is None:
        return base

    return OmegaConf.merge(base, node)


def to_dict(cfg: Any) -> dict:
    """Resolve a config to a plain dict, for JSON logs and worker pickling."""
    if isinstance(cfg, DictConfig):
        return OmegaConf.to_container(cfg, resolve=True)

    return OmegaConf.to_container(OmegaConf.structured(cfg), resolve=True)
