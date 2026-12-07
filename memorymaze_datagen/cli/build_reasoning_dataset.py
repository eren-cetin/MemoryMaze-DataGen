"""Build a Memory Maze reasoning trajectory dataset as WebDataset shards.

Each sample is one forward-only episode (one seed) from
``rollout.reasoning.rollout_reasoning_episode``: a single continuous walk cut into a
prefix (the context a model is given) and a continuation (what it has to extend
into). The continuation carries the ``seen_mask`` -- per pixel, whether the prefix
already observed that surface.

The shards use the retrieval schema verbatim (``data.retrieval_webdataset``): prefix ->
``fwd``, continuation -> ``bwd``, ``turn`` zero-length, so every retrieval reader loads
them unchanged; ``dataset.json`` records the mapping under ``legs``. ``layout=flat``
instead writes each array once over the whole episode into ``shard-%06d.tar`` under
``r%06d`` keys (the converted-dataset schema); the leg counts stay in the ``json``.

Configured with Hydra (configs/build_reasoning_dataset.yaml + configs/trajectory/).
Local generation (``remote=null``) is parallel and resumable -- shards are built across
a process pool and a killed run continues from the shards already on disk. Set
``remote=<host>`` to stream single-process to a cluster over SSH instead.

    python -m memorymaze_datagen.cli.build_reasoning_dataset
    python -m memorymaze_datagen.cli.build_reasoning_dataset \
        trajectory.n_forward=101 trajectory.n_return=300
    python -m memorymaze_datagen.cli.build_reasoning_dataset n_samples=5000 jobs=64 remote=null
    python -m memorymaze_datagen.cli.build_reasoning_dataset \
        layout=flat include_depth=false render=noborder      # encoder-facing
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
from ..rollout.reasoning import rollout_reasoning_episode

log = logging.getLogger(__name__)

_CONF = str(Path(__file__).resolve().parents[2] / "configs")

_BASENAME = "train-%06d.tar"
# The flat layout uses the converted dataset's shard name.
_FLAT_BASENAME = "shard-%06d.tar"

# What the retrieval leg names mean for a reasoning episode. Recorded in dataset.json
# so the shards are self-describing: the members say fwd/bwd, the walk never turns.
_LEG_ROLES = {
    "fwd": "prefix -- the context frames, and the seen_mask's reference set",
    "turn": "empty (a reasoning episode has no rotation block)",
    "bwd": "continuation -- the frames to extend into, masked against the prefix",
}


def _build_reasoning_samples(indices, ctx):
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
        ep = rollout_reasoning_episode(base_seed + i, traj, render)
        yield retrieval_sample_dict(f"{prefix}{i:06d}", ep, include_depth, layout)


@hydra.main(version_base=None, config_path=_CONF, config_name="build_reasoning_dataset")
def main(cfg: DictConfig) -> None:
    """Generate ``n_samples`` prefix/continuation episodes as WebDataset shards.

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
    # Fail here rather than in every worker, before the pool and the env are built.
    if traj.n_turn:
        raise ValueError(
            f"a reasoning episode has no rotation block, got trajectory.n_turn={traj.n_turn}; "
            "use trajectory=reasoning (or set trajectory.n_turn=0)"
        )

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
            _build_reasoning_samples(range(n_samples), ctx), maxcount=sps,
            compress=bool(cfg.compress),
        )
    else:
        dest = cfg.local_dir
        _, n_built, n_skipped, _ = write_sharded_dataset(
            local_dir=cfg.local_dir, basename=basename,
            n_samples=n_samples, samples_per_shard=sps,
            build_samples=_build_reasoning_samples, ctx=ctx,
            jobs=jobs, num_workers=num_workers, worker_id=worker_id,
            overwrite=bool(cfg.get("overwrite", False)), verify=bool(cfg.get("verify", False)),
            compress=bool(cfg.compress),
        )
        present = sum((Path(cfg.local_dir) / (basename % s)).exists() for s in range(n_shards))
        log.info("reasoning shards: %d built, %d skipped; %d/%d present on disk",
                 n_built, n_skipped, present, n_shards)

    if worker_id == 0:
        name = "memory-maze-trajectory-reasoning"
        if flat:
            name += "-flat"
        write_sidecar(cfg.remote, cfg.remote_dir, cfg.local_dir, {
            "name": name,
            "format": "webdataset",
            "layout": layout,
            "n_samples": n_samples,
            "shards": [basename % s for s in range(n_shards)],
            "fields": retrieval_fields(include_depth, bool(render.visibility.enabled), flat),
            # The members carry the retrieval leg names; this says what they hold here.
            "legs": _LEG_ROLES,
            "n_prefix": traj.n_forward,
            "n_continuation": traj.n_return,
            "trajectory": to_dict(traj),
            "render": to_dict(render),
        })
        log.info("wrote dataset.json to %s (%d samples, %d shards)", dest, n_samples, n_shards)


if __name__ == "__main__":
    main()
