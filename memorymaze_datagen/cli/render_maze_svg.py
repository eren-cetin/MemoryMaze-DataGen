"""Write top-down SVG figures for episodes of a built retrieval dataset.

Configured with Hydra (configs/render_maze_svg.yaml). Reads the maze layout, the
per-cell texture assignment and the agent path straight out of the shards -- no env
rollout, and the image/depth members are never extracted -- and writes one
``topdown_<key>.svg`` per episode into the Hydra run dir.

    uv run mmz-render-svg dataset=<shard dir>
"""

import logging
from pathlib import Path

import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig

from ..visulization import iter_episodes, sample_indices, topdown_svg, write_frames

_CONF = str(Path(__file__).resolve().parents[2] / "configs")
log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=_CONF, config_name="render_maze_svg")
def main(cfg: DictConfig) -> None:
    """Write a top-down SVG for the first ``n_samples`` episodes of a dataset."""
    # hydra.job.chdir moves cwd into the run dir, so resolve the input dataset against
    # the original launch dir; the figures stay in the run dir.
    dataset = Path(to_absolute_path(cfg.dataset))
    legs = list(cfg.legs)
    stride = int(cfg.frame_stride)

    written = 0
    for episode in iter_episodes(dataset, limit=int(cfg.n_samples), images=stride > 0):
        # One source of truth for the sampled frames: the same indices number the map
        # and name the PNGs, so marker 3 is frame3's file.
        samples = sample_indices(episode, legs, stride)
        svg = topdown_svg(
            episode,
            cell=int(cfg.cell_px),
            legs=legs,
            border=bool(cfg.border),
            line_width=float(cfg.line_width),
            floor_opacity=float(cfg.floor_opacity),
            legend=bool(cfg.legend),
            samples=samples,
        )
        out = Path(f"topdown_{episode['key']}.svg")
        out.write_text(svg)
        log.info("wrote %s\t(seed %s)", out.resolve(), episode["meta"].get("seed"))
        written += 1

        if samples:
            frame_dir = Path(f"pov_{episode['key']}")
            paths = write_frames(episode, frame_dir, samples, size=int(cfg.frame_px))
            log.info(
                "wrote %d first-person frame(s) to %s\t(every %d frames)",
                len(paths),
                frame_dir.resolve(),
                stride,
            )

    if written == 0:
        raise SystemExit(f"no episodes found under {dataset}")


if __name__ == "__main__":
    main()
