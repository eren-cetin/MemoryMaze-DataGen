"""Build a pose-probe dataset: retrieval-set forward legs + teleport-rendered query legs.

Same shard format as ``build_retrieval_dataset`` (the turn leg is empty), with the probe
schedule recorded under ``json["probe"]`` per sample. Use ``base_seed=1000`` to reuse the
mazes and forward legs of the existing ``401x64x64`` retrieval set.

    MUJOCO_GL=egl uv run python -m memorymaze_datagen.cli.build_probe_dataset probe.kind=heading n_samples=16
"""

import logging
import math
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from ..config import RenderConfig, TrajectoryConfig, merge, to_dict
from ..data.maze_zip import write_sidecar
from ..data.retrieval_webdataset import RETRIEVAL_FIELD_SCHEMA, retrieval_sample_dict
from ..data.webdataset_io import write_sharded_dataset
from ..rollout.probe_views import rollout_probe_episode

log = logging.getLogger(__name__)

_CONF = str(Path(__file__).resolve().parents[2] / "configs")
_BASENAME = "train-%06d.tar"


def _build_probe_samples(indices, ctx):
    """Yield encoded sample dicts for the given episode indices (spawn-pool worker body)."""
    for i in indices:
        ep, meta = rollout_probe_episode(
            int(ctx["base_seed"]) + i, ctx["trajectory"], ctx["render"], ctx["probe"]
        )
        sample = retrieval_sample_dict(f"{i:06d}", ep, bool(ctx["include_depth"]))
        sample["json"]["probe"] = meta
        yield sample


@hydra.main(version_base=None, config_path=_CONF, config_name="build_probe_dataset")
def main(cfg: DictConfig) -> None:
    """Generate ``n_samples`` probe episodes as WebDataset shards (local, parallel, resumable)."""
    OmegaConf.resolve(cfg)
    traj = merge(TrajectoryConfig, cfg.trajectory)
    render = merge(RenderConfig, cfg.render)
    n_samples, sps = int(cfg.n_samples), int(cfg.samples_per_shard)
    ctx = {
        "trajectory": traj,
        "render": render,
        "base_seed": int(cfg.base_seed),
        "include_depth": bool(cfg.include_depth),
        "probe": OmegaConf.to_container(cfg.probe),
    }
    _, n_built, n_skipped, _ = write_sharded_dataset(
        local_dir=cfg.local_dir, basename=_BASENAME,
        n_samples=n_samples, samples_per_shard=sps,
        build_samples=_build_probe_samples, ctx=ctx,
        jobs=int(cfg.jobs), num_workers=int(cfg.num_workers), worker_id=int(cfg.worker_id),
        overwrite=bool(cfg.get("overwrite", False)), verify=bool(cfg.get("verify", False)),
        compress=bool(cfg.compress),
    )
    n_shards = math.ceil(n_samples / sps)
    log.info("probe shards: %d built, %d skipped", n_built, n_skipped)

    if int(cfg.worker_id) == 0:
        write_sidecar(None, None, cfg.local_dir, {
            "name": "memory-maze-pose-probe",
            "format": "webdataset",
            "n_samples": n_samples,
            "shards": [_BASENAME % s for s in range(n_shards)],
            "fields": RETRIEVAL_FIELD_SCHEMA,
            "probe": OmegaConf.to_container(cfg.probe),
            "trajectory": to_dict(traj),
            "render": to_dict(render),
        })
        log.info("wrote dataset.json to %s (%d samples, %d shards)", cfg.local_dir, n_samples, n_shards)


if __name__ == "__main__":
    main()
