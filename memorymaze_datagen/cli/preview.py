"""Render one episode to a journey video + machine-readable trajectory log.

Configured with Hydra (configs/preview.yaml + configs/trajectory/):

    uv run mmz-preview
    uv run mmz-preview seed=3 trajectory=retrieval
    uv run mmz-preview trajectory.n_forward=200 trajectory.turn_thresh=0.8
"""

import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig

from ..config import RenderConfig, TrajectoryConfig, merge
from ..render.video import journey_triptych, write_video
from ..rollout.episode import rollout_episode
from ..rollout.logging import write_trajectory_log

_CONF = str(Path(__file__).resolve().parents[2] / "configs")
log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=_CONF, config_name="preview")
def main(cfg: DictConfig) -> None:
    """Render one episode to a journey video and a machine-readable log."""
    traj = merge(TrajectoryConfig, cfg.trajectory)
    render = merge(RenderConfig, cfg.render)
    ep = rollout_episode(cfg.seed, traj, render)

    video = render.video
    write_video(cfg.out, journey_triptych(ep, video.depth_vis_max), fps=video.fps)

    stuck = write_trajectory_log(cfg.log, ep)

    log.info(
        "wrote %s (N=%d K=%d M=%d, pad=%s, stuck=%s, n_stuck_runs=%d, max_run=%d)",
        cfg.log,
        ep["n_forward"],
        ep["n_turn"],
        ep["n_return"],
        ep["padding"],
        stuck["stuck"],
        stuck["n_stuck_runs"],
        stuck["max_stuck_run"],
    )

    if stuck["stuck"]:
        log.warning("agent got stuck during locomotion; see the stuck 'runs' in %s", cfg.log)


if __name__ == "__main__":
    main()
