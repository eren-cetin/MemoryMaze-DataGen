"""Sharded WebDataset I/O for the retrieval (there-and-back) episode dataset.

Each sample is one there-and-back episode (one seed), stored **split into its three
legs** -- ``fwd`` (forward), ``turn`` (in-place 180 spin), ``bwd`` (reverse) --
the way :mod:`data.nvs_webdataset` splits a pair into ``ctxt`` / ``tgt``. Every
per-frame array (``image``, ``depth``, ``seen_mask``, ``agent_pos``, ``agent_dir``)
is written once per leg, so a consumer can load a single leg without slicing. The
maze layout is shared across legs, and rich per-episode metadata (the exact frame
split plus a stuck summary) rides in the ``json``.

``seen_mask`` is what makes the turn and reverse legs scorable: per pixel, whether
that surface was already observed during the forward leg, so metrics can be
restricted to what the model could have retrieved rather than invented.

Encoder: :func:`retrieval_sample_dict`. Reader: :func:`load_retrieval_webdataset`.
"""

from __future__ import annotations

import io
import json

import numpy as np

from .webdataset_io import streaming_pipeline

# The three legs of a there-and-back episode, and the per-frame arrays sliced into
# each. ``image`` is sourced from the episode's ``rgb`` (named ``image`` to match the
# NVS legs). The two optional fields are stored only when the episode carries them:
# ``depth`` when ``include_depth``, ``seen_mask`` when ``render.visibility.enabled``.
_LEGS = ("fwd", "turn", "bwd")
_LEG_FIELDS = ("image", "depth", "seen_mask", "agent_pos", "agent_dir")
_OPTIONAL_LEG_FIELDS = ("depth", "seen_mask")

RETRIEVAL_FIELD_SCHEMA = {
    "{fwd,turn,bwd}.image.npy": "(T_leg,64,64,3) uint8 egocentric RGB per leg (fwd|turn|bwd)",
    "{fwd,turn,bwd}.depth.npy": "(T_leg,64,64) f16 z-depth in cells (inf=sky); omitted if no depth",
    "{fwd,turn,bwd}.seen_mask.npy": (
        "(T_leg,64,64) uint8 0=surface the fwd leg never saw, 1=surface it saw, "
        "2=no geometry (sky/border); omitted if not computed"
    ),
    "{fwd,turn,bwd}.agent_pos.npy": "(T_leg,2) float32 agent (x,y) in cells",
    "{fwd,turn,bwd}.agent_dir.npy": "(T_leg,2) float32 heading vector",
    "maze_layout.npy": "(n,n) uint8 1=floor 0=wall (shared by the legs); n is trajectory.size",
    "cell_texture.npy": (
        "(n+2,n+2) uint8 texture index into json.textures; [1:-1,1:-1] aligns with maze_layout, "
        "outer ring = border wall. The only record of the seed-drawn wall colour"
    ),
    "json": (
        "per-episode metadata; n_forward/n_turn/n_return are the per-leg frame counts, "
        "forward_cell_coverage the share of open cells the forward leg walked, "
        "textures the {names,kinds,rgb} lists cell_texture indexes"
    ),
}

# The same episode written unsliced, under the member names of the re-rendered training
# set (:mod:`data.rerender_webdataset`), so a loader built for that set reads these
# shards too. The leg split is not lost: it stays in json.n_forward / n_turn / n_return.
RETRIEVAL_FLAT_FIELD_SCHEMA = {
    "image.npy": "(T,64,64,3) uint8 egocentric RGB over the whole episode (fwd + turn + bwd)",
    "depth.npy": "(T,64,64) f16 z-depth in cells (inf=sky); omitted if no depth",
    "seen_mask.npy": (
        "(T,64,64) uint8 0=surface the fwd leg never saw, 1=surface it saw, "
        "2=no geometry (sky/border); omitted if not computed"
    ),
    "agent_pos.npy": "(T,2) float32 agent (x,y) in cells",
    "agent_dir.npy": "(T,2) float32 heading vector",
    "maze_layout.npy": "(n,n) uint8 1=floor 0=wall; n is trajectory.size",
    "cell_texture.npy": (
        "(n+2,n+2) uint8 texture index into json.textures; [1:-1,1:-1] aligns with maze_layout, "
        "outer ring = border wall. The only record of the seed-drawn wall colour"
    ),
    "json": (
        "per-episode metadata; n_forward/n_turn/n_return are the per-leg frame counts, so the "
        "fwd|turn|bwd split stays recoverable from the flat frame axis"
    ),
}


def retrieval_fields(include_depth, include_seen_mask, flat=False):
    """The sidecar field schema, dropping whichever optional entries are not stored.

    Shared by every writer of these shards -- the ``build_retrieval_dataset`` CLI and
    the UI's Save button -- so a ``dataset.json`` always describes the members that
    are actually on disk, from one source of truth.
    """
    schema = RETRIEVAL_FLAT_FIELD_SCHEMA if flat else RETRIEVAL_FIELD_SCHEMA
    dropped = ()
    if not include_depth:
        dropped += ("depth",)
    if not include_seen_mask:
        dropped += ("seen_mask",)

    return {k: v for k, v in schema.items() if not any(d in k for d in dropped)}


def leg_slices(episode):
    """Frame ``(start, stop)`` for each leg from the ``n_forward`` / ``n_turn`` split.

    Shared with the shard reader (:mod:`visulization.episodes`), which uses it to slice
    a flat-layout episode back into legs, so writer and reader cannot disagree on where
    the boundaries fall.
    """
    n_f = int(episode["n_forward"])
    n_t = int(episode["n_turn"])
    return {"fwd": (0, n_f), "turn": (n_f, n_f + n_t), "bwd": (n_f + n_t, None)}


def retrieval_sample_dict(key, episode, include_depth=True, layout="legs") -> dict:
    """Build a WebDataset sample dict for one episode, split into fwd | turn | bwd legs.

    ``episode`` is a ``rollout.rollout_episode`` dict. Each per-frame array is sliced
    into the three legs and written as ``<leg>.<field>.npy``; the maze layout is
    shared. The metadata carries the exact forward | turn | return frame split plus a
    machine-readable stuck summary downstream can filter on.

    Args:
        key: WebDataset sample key (the tar member prefix).
        episode: A ``rollout.rollout_episode`` dict.
        include_depth: Store the depth raycast as well as the RGB.
        layout: ``"legs"`` for the sliced ``<leg>.<field>.npy`` members, or ``"flat"``
            to write each array once over the whole episode as ``<field>.npy``. The
            flat layout matches the re-rendered training set; the leg counts stay in
            the metadata either way.
    """
    # Source arrays keyed by output field name (rgb -> image, matching the NVS legs).
    src = {
        "image": np.asarray(episode["rgb"], dtype=np.uint8),
        "agent_pos": np.asarray(episode["agent_pos"], dtype=np.float32),
        "agent_dir": np.asarray(episode["agent_dir"], dtype=np.float32),
    }
    if include_depth:
        # fp16 halves depth storage; the raycast range (~cells) is well within
        # float16's dynamic range, and inf (sky) is representable.
        src["depth"] = np.asarray(episode["depth"], dtype=np.float16)

    # Present only when the rollout computed it (render.visibility.enabled). Stored
    # for the forward leg too, where it is 1 wherever there is geometry -- a forward
    # frame belongs to its own reference set -- so the legs stay uniform.
    if "seen_mask" in episode:
        src["seen_mask"] = np.asarray(episode["seen_mask"], dtype=np.uint8)

    sample = {"__key__": key}
    if layout == "flat":
        for field, arr in src.items():
            sample[f"{field}.npy"] = arr
    else:
        for leg, (a, b) in leg_slices(episode).items():
            for field, arr in src.items():
                sample[f"{leg}.{field}.npy"] = arr[a:b]

    sample["maze_layout.npy"] = np.asarray(episode["maze_layout"], dtype=np.uint8)
    if "cell_texture" in episode:
        sample["cell_texture.npy"] = np.asarray(episode["cell_texture"], dtype=np.uint8)

    st = episode.get("stuck", {})
    sample["json"] = {
        "seed": episode["seed"],
        "n_frames": int(episode["rgb"].shape[0]),
        # Exact N/K/M structure: forward | rotation | reverse.
        "n_forward": episode["n_forward"],
        "n_turn": episode["n_turn"],
        "n_return": episode["n_return"],
        "n_stop": episode.get("n_stop", 0),
        "n_spin": episode.get("n_spin", 0),
        "padding": episode.get("padding", {}),
        # Share of the maze the forward leg walked, to filter or stratify on.
        "forward_cell_coverage": episode.get("forward_cell_coverage"),
        "image_hw": list(episode["rgb"].shape[1:3]),
        "depth_units": "cells",
        "depth_sky_value": "inf",
        # Machine-readable stuck summary so downstream can flag/filter episodes.
        "stuck": {
            k: st[k]
            for k in ("stuck", "stationary_frac", "jam_frac", "n_stuck_runs", "max_stuck_run")
            if k in st
        },
    }

    if "cell_texture" in episode:
        # Parallel lists cell_texture indexes; `kinds` disambiguates the shared name 'blue'.
        sample["json"]["textures"] = {
            "names": list(episode["texture_names"]),
            "kinds": list(episode["texture_kinds"]),
            "rgb": [list(c) for c in episode["texture_rgb"]],
        }

    if "seen_mask" in src:
        # Self-describing on disk, so a consumer never has to guess the encoding.
        sample["json"]["seen_mask_codes"] = {"unseen": 0, "seen": 1, "no_geometry": 2}
        sample["json"]["seen_mask_reference"] = "fwd"

    return sample


def _decode_retrieval(sample):
    """Decode one raw tar sample into a ``{fwd, turn, bwd, maze_layout, meta}`` dict.

    Each leg is a nested ``{image, agent_pos, agent_dir}`` dict, plus ``depth`` and
    ``seen_mask`` when the shard carries them; the maze layout and metadata are
    shared at the top level.
    """

    def load(k):
        return np.load(io.BytesIO(sample[k]))

    out = {
        "__key__": sample["__key__"],
        "maze_layout": load("maze_layout.npy"),
        "meta": json.loads(sample["json"]) if isinstance(sample["json"], bytes) else sample["json"],
    }
    for leg in _LEGS:
        fields = [f for f in _LEG_FIELDS if f not in _OPTIONAL_LEG_FIELDS]
        fields += [f for f in _OPTIONAL_LEG_FIELDS if f"{leg}.{f}.npy" in sample]
        out[leg] = {f: load(f"{leg}.{f}.npy") for f in fields}

    return out


def load_retrieval_webdataset(
    urls,
    shard_shuffle=100,
    sample_shuffle=1000,
    split_nodes=True,
    split_workers=True,
    decode=True,
):
    """Build a streaming ``wds.DataPipeline`` over retrieval shards for distributed training.

    Shards are split across distributed **nodes** (``split_by_node``, from the
    ``RANK``/``WORLD_SIZE`` env) and DataLoader **workers** (``split_by_worker``),
    then shuffled at shard and sample level -- the standard large-scale streaming
    setup. Wrap the result in a plain ``torch.utils.data.DataLoader`` (no sampler;
    the pipeline handles sharding). Each item is the per-leg nested dict from
    :func:`_decode_retrieval` (``fwd`` / ``turn`` / ``bwd`` + shared ``maze_layout``),
    or the raw byte sample if ``decode=False``.

    Args:
        urls: Shard URL(s) -- a brace pattern (``train-{000000..000009}.tar``) or list.
        shard_shuffle: Shard-list shuffle buffer (0 to disable).
        sample_shuffle: In-stream sample shuffle buffer (0 to disable).
        split_nodes: Split shards across distributed nodes.
        split_workers: Split shards across DataLoader workers.
        decode: Decode ``.npy``/``json`` into arrays; if False, yield raw bytes.
    """
    return streaming_pipeline(
        urls,
        _decode_retrieval if decode else None,
        shard_shuffle=shard_shuffle,
        sample_shuffle=sample_shuffle,
        split_nodes=split_nodes,
        split_workers=split_workers,
    )
