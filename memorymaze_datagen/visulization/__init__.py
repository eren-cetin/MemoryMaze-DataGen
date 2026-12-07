"""Figure rendering: editable SVG top-down maps built straight from the shards."""

from .episodes import iter_episodes, shard_paths
from .frames import locate_frames, mask_rgb, sample_indices, save_frame, write_frames
from .topdown_svg import topdown_svg

__all__ = [
    "iter_episodes",
    "locate_frames",
    "mask_rgb",
    "sample_indices",
    "save_frame",
    "shard_paths",
    "topdown_svg",
    "write_frames",
]
