"""Video helpers: write frames to MP4 and compose the journey triptych."""

import os

import imageio
import numpy as np

from .depth import colorize_depth
from .topdown import topdown_video_from_poses
from .visibility import colorize_seen_mask

DEPTH_VIS_MAX = 8.0  # depth colorization far-clip (cells), for stable color
PANEL_PX = 256  # target side (px) of each journey-video panel before upscaling


def write_video(path, frames, fps=20, upscale=1):
    """Write a list of (H, W, 3) uint8 RGB frames to an MP4.

    Args:
        path: Output file path.
        frames: Sequence of RGB frames.
        fps: Output frame rate.
        upscale: Integer nearest-neighbor scaling. 1 by default because the
            journey triptych already upscales its panels to a viewable size.
    """
    if len(frames) == 0:
        print(f"  (skipping {path}: no frames)")
        return

    arr = np.asarray(frames)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)

    if upscale > 1:
        arr = np.repeat(np.repeat(arr, upscale, axis=1), upscale, axis=2)

    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    # macro_block_size=None avoids imageio resizing for non-multiple-of-16 dims
    imageio.mimsave(path, list(arr), fps=fps, macro_block_size=None)
    print(f"  wrote {path}  ({len(frames)} frames, {arr.shape[1]}x{arr.shape[2]})")


def journey_triptych(ep, depth_vis_max=DEPTH_VIS_MAX):
    """Build the side-by-side RGB | depth | top-down journey video.

    An episode carrying a ``seen_mask`` (``render.visibility.enabled``) gets a fourth
    panel: the RGB with never-observed surfaces tinted red and no-geometry pixels
    darkened, which is the quickest way to eyeball whether the mask tracks the maze.

    Args:
        ep: Episode dict with ``rgb`` (T,H,W,3) uint8, ``depth`` (T,H,W) float32
            metric (inf=sky), ``agent_pos``/``agent_dir`` (T,2), ``maze_layout``
            (n,n), ``n_forward``, and optionally ``seen_mask`` (T,H,W) uint8.
        depth_vis_max: Far-clip (cells) for the depth colorization scale.

    Returns:
        ``(T, P, k*P, 3)`` uint8 frames for ``k`` panels; the panel side ``P`` is the
        RGB resolution integer-upscaled to at least ``PANEL_PX`` (64px -> 4x).
    """
    rgb = np.asarray(ep["rgb"])
    n = int(ep["n_forward"])
    depth_color = colorize_depth(ep["depth"], vis_max=depth_vis_max)

    # Nearest upscale keeps small renders crisp and leaves large ones alone; the
    # top-down is drawn at the same side, else the panels cannot concatenate.
    res = rgb.shape[1]
    factor = max(1, PANEL_PX // res)
    panel = res * factor
    topdown = topdown_video_from_poses(
        ep["maze_layout"], ep["agent_pos"], ep["agent_dir"], n_forward=n, size=panel
    )
    up = lambda v: np.repeat(np.repeat(v, factor, axis=1), factor, axis=2)

    panels = [up(rgb), up(depth_color)]
    if "seen_mask" in ep:
        panels.append(up(colorize_seen_mask(ep["seen_mask"], rgb)))

    return np.concatenate([*panels, topdown], axis=2)
