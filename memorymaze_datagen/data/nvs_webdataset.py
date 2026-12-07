"""Sharded WebDataset I/O for the NVS pair dataset (streaming, multi-node).

Each sample is a **(ctxt, tgt) trajectory pair** on the same maze:

- ``ctxt`` -- the *context* trajectory: the views the model conditions on.
- ``tgt``  -- the *target* trajectory: novel views to synthesize. Same maze,
  same frame count, camera poses offset from ``ctxt`` (via ``nvs_method``: hard or jiggle).

They are stored as sharded ``.tar`` files so a large training run streams them
efficiently: shards are split across distributed **nodes** and DataLoader
**workers**, shuffled at shard and sample level, and read sequentially with
constant memory -- no full-dataset RAM cache.

Encoder: :func:`nvs_sample_dict` (one pair -> a WebDataset sample dict); the shards
themselves are written by the ``build_nvs_dataset`` CLI via the shared, parallel and
resumable :func:`data.webdataset_io.write_sharded_dataset` (or, for the single-process
SSH push, :func:`data.webdataset_io.stream_shards`). Reader: :func:`load_nvs_webdataset`
(returns a ``wds.DataPipeline`` ready to wrap in a ``DataLoader``).
"""

from __future__ import annotations

import io
import json

import numpy as np

from .webdataset_io import streaming_pipeline

# Per-pair fields inside a shard (``<key>.<field>``). ``.npy`` values are
# np.save-encoded by the writer; ``json`` holds the pair metadata.
NVS_FIELD_SCHEMA = {
    "ctxt.image.npy | tgt.image.npy": "(T,64,64,3) uint8 egocentric RGB (context | target)",
    "ctxt.agent_pos.npy | tgt.agent_pos.npy": "(T,2) float32 agent (x,y) in cells",
    "ctxt.agent_dir.npy | tgt.agent_dir.npy": "(T,2) float32 heading vector",
    "ctxt.depth.npy | tgt.depth.npy": "(T,64,64) float16 z-depth in cells; omitted if no depth",
    "maze_layout.npy": "(15,15) uint8 1=floor 0=wall (shared by the pair)",
    "json": "per-pair metadata (seed, n_forward/n_turn/n_return, jiggle params, ...)",
}

_LEG_FIELDS = ("image", "agent_pos", "agent_dir")


def nvs_sample_dict(key, ctxt, tgt, meta, include_depth=True) -> dict:
    """Build a WebDataset sample dict for one ``(ctxt, tgt)`` pair.

    ``ctxt`` / ``tgt`` are episode-like dicts (``rgb``, ``agent_pos``,
    ``agent_dir``, optional ``depth``, ``maze_layout``). The maze layout is shared,
    so it is stored once. ``meta`` is JSON-serialisable per-pair metadata.
    """

    def leg(prefix, ep):
        out = {
            f"{prefix}.image.npy": np.asarray(ep["rgb"], dtype=np.uint8),
            f"{prefix}.agent_pos.npy": np.asarray(ep["agent_pos"], dtype=np.float32),
            f"{prefix}.agent_dir.npy": np.asarray(ep["agent_dir"], dtype=np.float32),
        }
        if include_depth and "depth" in ep:
            # fp16: halves depth storage; cell-range depths + inf (sky) fit float16.
            out[f"{prefix}.depth.npy"] = np.asarray(ep["depth"], dtype=np.float16)

        return out

    sample = {"__key__": key, "json": meta}
    sample.update(leg("ctxt", ctxt))
    sample.update(leg("tgt", tgt))
    sample["maze_layout.npy"] = np.asarray(ctxt["maze_layout"], dtype=np.uint8)
    return sample


def _decode_nvs(sample):
    """Decode one raw tar sample into a nested ``{ctxt, tgt, maze_layout, meta}`` dict."""

    def load(k):
        return np.load(io.BytesIO(sample[k]))

    out = {
        "__key__": sample["__key__"],
        "maze_layout": load("maze_layout.npy"),
        "meta": json.loads(sample["json"]) if isinstance(sample["json"], bytes) else sample["json"],
    }
    for leg in ("ctxt", "tgt"):
        out[leg] = {f: load(f"{leg}.{f}.npy") for f in _LEG_FIELDS}
        if f"{leg}.depth.npy" in sample:
            out[leg]["depth"] = load(f"{leg}.depth.npy")

    return out


def load_nvs_webdataset(
    urls,
    shard_shuffle=100,
    sample_shuffle=1000,
    split_nodes=True,
    split_workers=True,
    decode=True,
):
    """Build a streaming ``wds.DataPipeline`` over NVS shards for distributed training.

    Shards are split across distributed **nodes** (``split_by_node``, from the
    ``RANK``/``WORLD_SIZE`` env) and DataLoader **workers** (``split_by_worker``),
    then shuffled at shard and sample level -- the standard large-scale streaming
    setup. Wrap the result in a plain ``torch.utils.data.DataLoader`` (no sampler;
    the pipeline handles sharding). Each item is the nested dict from
    :func:`_decode_nvs` (or the raw byte sample if ``decode=False``).

    Args:
        urls: Shard URL(s) -- a brace pattern (``nvs-{000000..000009}.tar``) or list.
        shard_shuffle: Shard-list shuffle buffer (0 to disable).
        sample_shuffle: In-stream sample shuffle buffer (0 to disable).
        split_nodes: Split shards across distributed nodes.
        split_workers: Split shards across DataLoader workers.
        decode: Decode ``.npy``/``json`` into arrays; if False, yield raw bytes.
    """
    return streaming_pipeline(
        urls,
        _decode_nvs if decode else None,
        shard_shuffle=shard_shuffle,
        sample_shuffle=sample_shuffle,
        split_nodes=split_nodes,
        split_workers=split_workers,
    )
