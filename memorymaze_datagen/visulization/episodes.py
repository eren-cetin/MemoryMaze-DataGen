"""Read retrieval episodes straight out of the built ``.tar`` shards.

A top-down figure needs only the static maze and the agent's path, so this pulls the
maze layout, the per-cell texture assignment with its palette, and the per-leg pose,
and never touches the ``image`` / ``depth`` / ``seen_mask`` members -- an episode costs
a few kB rather than the hundreds of MB a 1601-frame one occupies on disk. Field names
and meanings are the ones in :data:`data.retrieval_webdataset.RETRIEVAL_FIELD_SCHEMA`.
"""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np

from ..data.retrieval_webdataset import leg_slices

LEGS = ("fwd", "turn", "bwd")
_POSE_FIELDS = ("agent_pos", "agent_dir")

# Members read out of the tar; every other member is skipped without being extracted.
_SHARED = ("maze_layout.npy", "cell_texture.npy", "json")

# Per-frame arrays fetched only with ``images``: the frames themselves and the mask saying
# which of their surfaces the forward leg had already seen.
_FRAME_FIELDS = ("image", "seen_mask")


def _wanted(images: bool) -> frozenset:
    """Member names to extract; the frames are opt-in because they dominate the size.

    Both layouts are covered: the leg-sliced ``<leg>.<field>.npy`` of the legs layout and
    the bare ``<field>.npy`` of the flat one.
    """
    fields = _POSE_FIELDS + (_FRAME_FIELDS if images else ())
    legged = tuple(f"{leg}.{f}.npy" for leg in LEGS for f in fields)
    return frozenset(_SHARED + legged + tuple(f"{f}.npy" for f in fields))


def shard_paths(dataset, pattern: str = "*.tar") -> list[Path]:
    """Shard paths for ``dataset``, which may be a shard directory or a single tar.

    The default glob catches both shard namings -- ``train-*.tar`` (legs) and
    ``shard-*.tar`` (flat) -- so a caller does not have to know which layout it has.
    """
    path = Path(dataset)
    return sorted(path.glob(pattern)) if path.is_dir() else [path]


def _episode(key: str, bufs: dict) -> dict:
    """Assemble one episode dict from its raw member buffers."""
    episode = {
        "key": key,
        "maze_layout": np.load(io.BytesIO(bufs["maze_layout.npy"])),
        "meta": json.loads(bufs["json"]),
    }
    # Optional: older shards may lack it.
    if "cell_texture.npy" in bufs:
        episode["cell_texture"] = np.load(io.BytesIO(bufs["cell_texture.npy"]))

    for leg in LEGS:
        # seen_mask is absent from shards built without render.visibility.enabled.
        fields = [f for f in _POSE_FIELDS + _FRAME_FIELDS if f"{leg}.{f}.npy" in bufs]
        episode[leg] = {f: np.load(io.BytesIO(bufs[f"{leg}.{f}.npy"])) for f in fields}

    # Flat layout: one unsliced block per field instead of per-leg members. Slice it back
    # into legs with the writer's own boundaries, so a caller sees one shape either way.
    # A forward-only episode (a hand-authored one) puts every frame in fwd and leaves the
    # other two legs empty, which is exactly what its n_turn/n_return of 0 mean.
    if not any(episode[leg] for leg in LEGS):
        flat = {f: np.load(io.BytesIO(bufs[f"{f}.npy"]))
                for f in _POSE_FIELDS + _FRAME_FIELDS if f"{f}.npy" in bufs}
        for leg, (a, b) in leg_slices(episode["meta"]).items():
            episode[leg] = {f: arr[a:b] for f, arr in flat.items()}

    return episode


def iter_episodes(
    dataset, limit: int | None = None, pattern: str = "*.tar", images: bool = False
):
    """Yield episode dicts in shard order.

    Each dict is ``{key, maze_layout, meta, fwd, turn, bwd}`` plus ``cell_texture`` when
    the shard carries it; every leg is a nested ``{agent_pos, agent_dir}``, and
    ``image`` / ``seen_mask`` too when ``images``. Keys are prefixed with the shard stem,
    since WebDataset numbers samples per shard and the bare key repeats across them.

    Args:
        dataset: Shard directory, or a single ``.tar``.
        limit: Stop after this many episodes; ``None`` reads them all.
        pattern: Shard glob used when ``dataset`` is a directory. The default catches
            both ``train-*.tar`` (legs) and ``shard-*.tar`` (flat).
        images: Also read the egocentric frames and their seen mask. They are two orders
            of magnitude larger than the rest of a sample, so they stay in the tar by
            default.
    """
    wanted = _wanted(images)
    n = 0
    for shard in shard_paths(dataset, pattern):
        with tarfile.open(shard) as tf:
            key, bufs = None, {}
            # A sample's members are contiguous in the tar (ShardWriter groups them),
            # so prefix-grouping streams a shard without holding it in memory.
            for mem in tf:
                if not mem.isfile():
                    continue
                k, _, field = mem.name.partition(".")
                if k != key:
                    if key is not None:
                        yield _episode(f"{shard.stem}-{key}", bufs)
                        n += 1
                        if limit is not None and n >= limit:
                            return
                    key, bufs = k, {}
                if field in wanted:
                    bufs[field] = tf.extractfile(mem).read()

            if key is not None:
                yield _episode(f"{shard.stem}-{key}", bufs)
                n += 1
                if limit is not None and n >= limit:
                    return
