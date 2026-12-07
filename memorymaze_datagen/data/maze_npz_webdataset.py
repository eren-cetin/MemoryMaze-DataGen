"""Sharded WebDataset I/O for the released Memory Maze ``.npz``-in-``.zip`` dataset.

The released Memory Maze dataset ships as ``.zip`` archives of one ``.npz`` per
episode. This module holds the *schema* for re-storing those episodes in the same
sharded-``.tar`` WebDataset layout the generator uses (see
:mod:`data.retrieval_webdataset` / :mod:`data.nvs_webdataset`): one sample per
episode, each array written as ``<field>.npy`` plus a ``json`` metadata blob.

It mirrors the retrieval/nvs modules -- an encoder (:func:`episode_sample_dict`) and
a field schema -- while the ``convert_maze_zip`` CLI drives the shared, parallel and
resumable :func:`data.webdataset_io.write_sharded_dataset`. The ``.npz`` layout is
the release one (mirrored by :data:`data.maze_zip.MAZE_NPZ_SCHEMA`): ``image``,
``agent_pos``, ``agent_dir``, ``maze_layout`` (constant over T), plus the RL extras
``target*``/``targets*``/``action``/``reward``/``terminal``/``reset``.
"""

from __future__ import annotations

import io
import zipfile

import numpy as np

# Per-field output dtype. float64 pose/target/action arrays downcast to float32
# (matches the retrieval/nvs schema); image stays uint8, flags stay bool. Fields not
# listed keep their source dtype.
_DTYPES = {
    "image": np.uint8,
    "agent_pos": np.float32,
    "agent_dir": np.float32,
    "target_pos": np.float32,
    "target_vec": np.float32,
    "targets_pos": np.float32,
    "targets_vec": np.float32,
    "target_color": np.float32,
    "action": np.float32,
    "reward": np.float32,
    "terminal": np.bool_,
    "reset": np.bool_,
    "maze_layout": np.uint8,
}


def build_manifest(zip_paths) -> list[tuple[str, str]]:
    """List ``(zip_path, entry_name)`` for every ``.npz`` episode, deterministically.

    Ordered by (zip path, entry name) so a sample's global index is stable regardless
    of which worker builds it -- the invariant :func:`data.webdataset_io.write_sharded_dataset`
    relies on for byte-identical, resumable output.
    """
    manifest: list[tuple[str, str]] = []
    for zp in sorted(str(p) for p in zip_paths):
        with zipfile.ZipFile(zp) as zf:
            for name in sorted(n for n in zf.namelist() if n.endswith(".npz")):
                manifest.append((zp, name))
    return manifest


def episode_sample_dict(key: str, npz, source: str, depth=None) -> dict:
    """Encode one episode ``NpzFile`` into a WebDataset sample dict.

    Every array becomes ``<field>.npy`` (float64 downcast to float32 per
    :data:`_DTYPES`); ``maze_layout`` is deduplicated from its per-frame
    ``(T,15,15)`` form to a single ``(15,15)`` grid (constant over the episode),
    matching the generator's schema. The ``json`` blob carries provenance.

    Args:
        key: WebDataset sample key (must be dot-free; the tar groups on the prefix).
        npz: An open ``numpy`` ``NpzFile`` for one episode.
        source: Original ``.npz`` entry name, stored in the metadata.
        depth: Optional ``(T, H, W)`` metric z-depth (cells, ``inf`` = sky); when
            given it is stored as ``depth.npy`` (float16), matching the generator's
            retrieval/nvs depth encoding.
    """
    sample = {"__key__": key}
    n_frames = None
    for field in npz.files:
        arr = npz[field]
        dtype = _DTYPES.get(field, arr.dtype)
        if field == "maze_layout":
            # (T,15,15) constant grid -> store one (15,15).
            arr = arr[0] if arr.ndim == 3 else arr
        else:
            n_frames = arr.shape[0] if n_frames is None else n_frames
        sample[f"{field}.npy"] = np.ascontiguousarray(arr, dtype=dtype)

    meta = {
        "source_file": source,
        "n_frames": int(n_frames) if n_frames is not None else None,
        "image_hw": list(npz["image"].shape[1:3]) if "image" in npz.files else None,
    }
    if depth is not None:
        # fp16 halves depth storage; cell-range depths + inf (sky) fit float16.
        sample["depth.npy"] = np.ascontiguousarray(depth, dtype=np.float16)
        meta["depth_units"] = "cells"
        meta["depth_sky_value"] = "inf"

    sample["json"] = meta
    return sample


def manifest_field_schema(manifest, include_depth: bool = False) -> dict:
    """Field -> description for the ``dataset.json`` sidecar, from the first episode.

    Reflects what is actually stored (dtype after downcast, ``maze_layout`` collapsed
    to ``(15,15)``), so the sidecar never drifts from the encoder. With
    ``include_depth`` the raycast ``depth.npy`` field is documented too.
    """
    zip_path, entry = manifest[0]
    with zipfile.ZipFile(zip_path) as zf, io.BytesIO(zf.read(entry)) as buf:
        npz = np.load(buf, allow_pickle=False)
        schema = {}
        for field in npz.files:
            arr = npz[field]
            if field == "maze_layout":
                shape = "(15,15)"
            else:
                shape = f"(T,{','.join(map(str, arr.shape[1:]))})" if arr.ndim > 1 else "(T,)"
            schema[f"{field}.npy"] = f"{shape} {np.dtype(_DTYPES.get(field, arr.dtype))}"
    if include_depth:
        schema["depth.npy"] = "(T,H,W) float16 metric z-depth in cells (inf=sky)"
    schema["json"] = "per-episode metadata (source_file, n_frames, image_hw)"
    return schema
