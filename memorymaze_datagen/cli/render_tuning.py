r"""Render one journey video for a single trajectory-hyperparameter config.

Configured with Hydra (configs/render_tuning.yaml). Renders one comparable
video; sweep the knobs with Hydra multirun, e.g.:

    uv run mmz-render-tuning -m \
        trajectory.turn_thresh=0.8,1.2,1.6 out='tuning/turn_${trajectory.turn_thresh}.mp4'
"""

import logging
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig

from ..config import RenderConfig, TrajectoryConfig, merge
from ..render.video import journey_triptych, write_video
from ..rollout.episode import rollout_episode

_CONF = str(Path(__file__).resolve().parents[2] / "configs")
log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=_CONF, config_name="render_tuning")
def main(cfg: DictConfig) -> None:
    """Render one journey video for the given trajectory config and log metrics."""
    traj = merge(TrajectoryConfig, cfg.trajectory)
    render = merge(RenderConfig, cfg.render)
    ep = rollout_episode(cfg.seed, traj, render, verbose=False)

    pos, ml = ep["agent_pos"], ep["maze_layout"]
    disp = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    on_floor = all(ml[int(y), int(x)] == 1 for x, y in pos)
    log.info(
        "advance_radius=%s turn_thresh=%s clearance=%s: T=%d stationary=%.2f "
        "end_pos_err=%s on_floor=%s",
        traj.advance_radius,
        traj.turn_thresh,
        traj.smooth_clearance,
        len(pos),
        np.mean(disp < 0.01),
        ep["end_pos_err"],
        on_floor,
    )

    video = render.video
    write_video(cfg.out, journey_triptych(ep, video.depth_vis_max), fps=video.fps)


if __name__ == "__main__":
    main()
