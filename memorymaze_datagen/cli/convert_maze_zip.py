"""Convert the released Memory Maze ``.npz``-in-``.zip`` dataset to sharded WebDataset.

The released dataset ships as ``.zip`` archives of one ``.npz`` per episode
(``train-part*.zip``, ``eval.zip``). This re-stores them in the generator's sharded
``.tar`` WebDataset layout (``shard-%06d.tar`` + ``dataset.json``), one sample per
episode, via the shared, parallel and resumable
:func:`data.webdataset_io.write_sharded_dataset`. It composes with a SLURM array
exactly like the builders: set ``num_workers``/``worker_id`` and each task owns a
disjoint shard slice; rerun the same command to resume (present shards are skipped).

Configured with Hydra (configs/convert_maze_zip.yaml):

    uv run mmz-convert-zip inputs='[data/eval.zip]' output_dir=out/eval jobs=16
    uv run mmz-convert-zip inputs='[data/train-part0.zip,data/train-part1.zip]' \
        output_dir=out/train jobs=64
    uv run mmz-convert-zip inputs='[data/eval.zip]' output_dir=out/eval include_depth=true
    # or: python -m memorymaze_datagen.cli.convert_maze_zip inputs='[...]' output_dir=...

With ``include_depth=true`` a per-frame ground-truth z-depth map is raycast from the
maze topology + agent pose (:func:`render.depth.compute_zdepth_maps`) and stored as
``depth.npy``. That raycast is torch/GPU-accelerated; see the config for the CPU-slow /
per-worker-CUDA-context caveats. The per-episode schema lives in
:mod:`data.maze_npz_webdataset`.
"""

from __future__ import annotations

import io
import logging
import math
import zipfile
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from ..config import RenderConfig, merge
from ..data.maze_npz_webdataset import build_manifest, episode_sample_dict, manifest_field_schema
from ..data.maze_zip import write_sidecar
from ..data.webdataset_io import write_sharded_dataset

log = logging.getLogger(__name__)

_CONF = str(Path(__file__).resolve().parents[2] / "configs")

_BASENAME = "shard-%06d.tar"

# Per-process cache of open zip handles so a shard whose episodes share a zip opens
# it once. Populated inside the (spawn) worker; never crosses the process boundary.
_ZIP_CACHE: dict[str, zipfile.ZipFile] = {}


def _zip(path: str) -> zipfile.ZipFile:
    """Return a cached open ``ZipFile`` for ``path`` (per worker process)."""
    zf = _ZIP_CACHE.get(path)
    if zf is None:
        zf = zipfile.ZipFile(path)
        _ZIP_CACHE[path] = zf
    return zf


def _episode_depth(npz, render) -> np.ndarray:
    """Raycast per-frame z-depth for one episode; ``(T, H, W)`` float32 in cells.

    Lazy-imports torch so the depth-free path never pays the import. Depth is derived
    from the constant ``maze_layout`` plus the per-frame agent pose, at the RGB frame
    resolution, so it is pixel-aligned with ``image``.
    """
    from ..render.depth import compute_zdepth_maps  # lazy: torch only when depth is on

    ml = npz["maze_layout"]
    ml = ml[0] if ml.ndim == 3 else ml
    if "image" in npz.files:
        h, w = int(npz["image"].shape[1]), int(npz["image"].shape[2])
    else:
        h = w = 64
    # The blanked ring is derived from this episode's own frame size, so a source
    # rendered at 128 or 256 is masked correctly without hand-setting the width.
    depth = compute_zdepth_maps(ml, npz["agent_pos"], npz["agent_dir"], render, height=h, width=w)
    return depth.detach().cpu().numpy()


def _build_convert_samples(indices, ctx):
    """Yield encoded WebDataset sample dicts for the given global episode ``indices``.

    Runs inside a worker process (must stay importable at module level for the
    ``spawn`` pool). ``ctx`` carries the manifest (so each index maps to its
    ``(zip, entry)``) plus the depth settings.
    """
    manifest = ctx["manifest"]
    include_depth = ctx["include_depth"]
    render = ctx["render"]
    for i in indices:
        zip_path, entry = manifest[i]
        with io.BytesIO(_zip(zip_path).read(entry)) as buf:
            npz = np.load(buf, allow_pickle=False)
            depth = _episode_depth(npz, render) if include_depth else None
            yield episode_sample_dict(f"{i:07d}", npz, source=entry, depth=depth)


@hydra.main(version_base=None, config_path=_CONF, config_name="convert_maze_zip")
def main(cfg: DictConfig) -> None:
    """Convert ``cfg.inputs`` zips into a sharded WebDataset under ``cfg.output_dir``.

    Parallel + resumable via :func:`data.webdataset_io.write_sharded_dataset`. With
    ``cfg.include_depth`` each episode also gets a raycast ``depth.npy``.
    """
    OmegaConf.resolve(cfg)
    inputs = [str(p) for p in cfg.inputs]
    include_depth = bool(cfg.include_depth)
    render = merge(RenderConfig, cfg.render)
    sps = int(cfg.samples_per_shard)
    worker_id, num_workers = int(cfg.worker_id), int(cfg.num_workers)

    manifest = build_manifest(inputs)
    n_samples = len(manifest)
    if n_samples == 0:
        raise SystemExit(f"no .npz episodes found in {inputs}")

    ctx = {"manifest": manifest, "include_depth": include_depth, "render": render}
    n_shards = math.ceil(n_samples / sps)
    log.info(
        "worker %d/%d: %d episodes from %d zip(s) -> %d shards @ %d/shard (depth=%s)",
        worker_id, num_workers, n_samples, len(inputs), n_shards, sps, include_depth,
    )

    _, n_built, n_skipped, n_written = write_sharded_dataset(
        local_dir=cfg.output_dir,
        basename=_BASENAME,
        n_samples=n_samples,
        samples_per_shard=sps,
        build_samples=_build_convert_samples,
        ctx=ctx,
        jobs=int(cfg.jobs),
        num_workers=num_workers,
        worker_id=worker_id,
        overwrite=bool(cfg.overwrite),
        verify=bool(cfg.verify),
        compress=bool(cfg.compress),
    )
    log.info("worker %d: built %d, skipped %d, wrote %d samples",
             worker_id, n_built, n_skipped, n_written)

    # Worker 0 writes the sidecar once (mirrors the generator's builders).
    if worker_id == 0:
        write_sidecar(None, None, cfg.output_dir, {
            "name": "memory-maze-15x15-webdataset",
            "format": "webdataset",
            "n_samples": n_samples,
            "shards": [_BASENAME % s for s in range(n_shards)],
            "fields": manifest_field_schema(manifest, include_depth=include_depth),
            "source": {"zips": [Path(p).name for p in sorted(inputs)]},
        })
        log.info("wrote dataset.json to %s (%d samples, %d shards)",
                 cfg.output_dir, n_samples, n_shards)


if __name__ == "__main__":
    main()
