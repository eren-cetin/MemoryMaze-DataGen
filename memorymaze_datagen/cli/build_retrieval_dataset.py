"""Build a Memory Maze retrieval trajectory dataset as WebDataset shards.

Each sample is one there-and-back episode (one seed) from
``rollout.rollout_episode``, streamed as ``train-%06d.tar`` shards with the episode
split into its three legs (``fwd`` | ``turn`` | ``bwd``); see
``data.retrieval_webdataset`` for the on-disk schema. ``layout=flat`` instead writes
each array once over the whole episode into ``shard-%06d.tar`` under ``r%06d`` keys --
the converted-dataset schema; the leg counts stay in the ``json``.

Configured with Hydra (configs/build_retrieval_dataset.yaml + configs/trajectory/).
Local generation (``remote=null``) is parallel and resumable -- shards are built across
a process pool and a killed run continues from the shards already on disk. Set
``remote=<host>`` to stream single-process to a cluster over SSH instead.

    uv run mmz-build-retrieval                                     # local
    uv run mmz-build-retrieval n_samples=5000 jobs=64 remote=null  # 64-way, resumable
    uv run mmz-build-retrieval trajectory=retrieval n_samples=100
    uv run mmz-build-retrieval layout=flat include_depth=false render=noborder   # flat layout
    uv run mmz-build-retrieval remote=<host> remote_dir=<remote dir>   # SSH push
"""

import logging
import math
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from ..config import RenderConfig, TrajectoryConfig, merge, to_dict
from ..data.maze_zip import write_sidecar
from ..data.retrieval_webdataset import retrieval_fields, retrieval_sample_dict
from ..data.webdataset_io import stream_shards, write_sharded_dataset
from ..rollout.episode import rollout_episode

log = logging.getLogger(__name__)

_CONF = str(Path(__file__).resolve().parents[2] / "configs")

_BASENAME = "train-%06d.tar"
# The flat layout uses the converted dataset's shard name.
_FLAT_BASENAME = "shard-%06d.tar"


def _build_retrieval_samples(indices, ctx):
    """Yield encoded WebDataset sample dicts for the given global episode ``indices``.

    Runs inside a worker process (must stay importable at module level for the
    ``spawn`` pool). ``ctx`` is a plain-dict config snapshot (see :func:`main`).
    Determinism is per index: episode ``i`` always uses ``seed = base_seed + i``, so
    the bytes are independent of which worker builds which shard.
    """
    traj = ctx["trajectory"]
    render = ctx["render"]
    base_seed = int(ctx["base_seed"])
    include_depth = bool(ctx["include_depth"])
    layout = ctx["layout"]
    # 'r' prefix keeps flat keys disjoint from the re-rendered training set's.
    prefix = "r" if layout == "flat" else ""
    for i in indices:
        ep = rollout_episode(base_seed + i, traj, render)
        yield retrieval_sample_dict(f"{prefix}{i:06d}", ep, include_depth, layout)


@hydra.main(version_base=None, config_path=_CONF, config_name="build_retrieval_dataset")
def main(cfg: DictConfig) -> None:
    """Generate ``n_samples`` there-and-back episodes as WebDataset shards.

    Locally (``remote=null``) the shards are generated in parallel and resumably via
    :func:`data.webdataset_io.write_sharded_dataset` -- set ``jobs`` to the CPU count
    and rerun the same command to continue a killed run. With ``remote`` set the shards
    are streamed to the host over SSH in a single process (parallel + SSH is rejected;
    write to a shared filesystem instead).
    """
    OmegaConf.resolve(cfg)
    traj = merge(TrajectoryConfig, cfg.trajectory)
    render = merge(RenderConfig, cfg.render)
    include_depth = bool(cfg.get("include_depth", True))
    layout = str(cfg.get("layout", "legs"))
    if layout not in ("legs", "flat"):
        raise ValueError(f"layout must be 'legs' or 'flat', got {layout!r}")

    flat = layout == "flat"
    basename = _FLAT_BASENAME if flat else _BASENAME
    n_samples = int(cfg.n_samples)
    sps = int(cfg.samples_per_shard)
    jobs, num_workers, worker_id = int(cfg.jobs), int(cfg.num_workers), int(cfg.worker_id)

    ctx = {
        "trajectory": traj,
        "render": render,
        "base_seed": int(cfg.base_seed),
        "include_depth": include_depth,
        "layout": layout,
    }
    n_shards = math.ceil(n_samples / sps)

    if cfg.remote:
        if jobs > 1 or num_workers > 1:
            raise ValueError(
                "parallel generation writes to a shared filesystem, not over SSH; "
                "set remote=null and point local_dir at the (scratch) output dir"
            )

        dest, _ = stream_shards(
            cfg.remote, cfg.remote_dir, cfg.local_dir, basename,
            _build_retrieval_samples(range(n_samples), ctx), maxcount=sps,
            compress=bool(cfg.compress),
        )
    else:
        dest = cfg.local_dir
        _, n_built, n_skipped, _ = write_sharded_dataset(
            local_dir=cfg.local_dir, basename=basename,
            n_samples=n_samples, samples_per_shard=sps,
            build_samples=_build_retrieval_samples, ctx=ctx,
            jobs=jobs, num_workers=num_workers, worker_id=worker_id,
            overwrite=bool(cfg.get("overwrite", False)), verify=bool(cfg.get("verify", False)),
            compress=bool(cfg.compress),
        )
        present = sum((Path(cfg.local_dir) / (basename % s)).exists() for s in range(n_shards))
        log.info("retrieval shards: %d built, %d skipped; %d/%d present on disk",
                 n_built, n_skipped, present, n_shards)

    if worker_id == 0:
        name = "memory-maze-trajectory-reversal-flat" if flat else "memory-maze-trajectory-reversal"
        write_sidecar(cfg.remote, cfg.remote_dir, cfg.local_dir, {
            "name": name,
            "format": "webdataset",
            "layout": layout,
            "n_samples": n_samples,
            "shards": [basename % s for s in range(n_shards)],
            "fields": retrieval_fields(include_depth, bool(render.visibility.enabled), flat),
            "trajectory": to_dict(traj),
            "render": to_dict(render),
        })
        log.info("wrote dataset.json to %s (%d samples, %d shards)", dest, n_samples, n_shards)


if __name__ == "__main__":
    main()
