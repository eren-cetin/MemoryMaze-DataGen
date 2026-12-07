"""Schema for the re-rendered Memory Maze dataset.

Deliberately the same schema as the converted release -- same member names and
dtypes -- so it is a drop-in. Only ``image.npy`` changes; the rest is copied verbatim.

Size comes from gzipping the shard, not from changing the schema, so
``np.load(sample["image.npy"])`` still works (about 5x smaller).
"""

from __future__ import annotations

import io

import numpy as np

# Members this schema replaces or regenerates; everything else is copied verbatim.
_REPLACED = ("image.npy", "depth.npy", "json")


def rerendered_sample_dict(key, members, rgb, meta, depth=None, cell_texture=None) -> dict:
    """Encode one re-rendered episode into a WebDataset sample dict.

    Args:
        key: Sample key, kept identical to the source so global indices line up.
        members: The source episode's ``{member_name: bytes}``, ``<key>.<field>``.
        rgb: ``(T, H, W, 3)`` uint8 re-render, stored as ``image.npy``.
        meta: Per-episode metadata, stored as ``json``.
        depth: Recomputed ``(T, H, W)`` float16 depth, or None to omit it. Never
            copied from the source, whose outer ring was masked for the old border.
        cell_texture: ``(n+2, n+2)`` texture index, or None to omit it; the names/rgb it
            indexes ride in ``meta['textures']``.

    Returns:
        A sample dict. ``bytes`` are written verbatim by ``wds.TarWriter``; the
        ndarray becomes a standard ``.npy``.
    """
    sample = {"__key__": key, "image.npy": np.ascontiguousarray(rgb, dtype=np.uint8)}
    if depth is not None:
        sample["depth.npy"] = np.ascontiguousarray(depth, dtype=np.float16)

    if cell_texture is not None:
        sample["cell_texture.npy"] = np.ascontiguousarray(cell_texture, dtype=np.uint8)

    for name, blob in members.items():
        field = name.split(".", 1)[1] if "." in name else name
        if field not in _REPLACED:
            sample[field] = blob
    sample["json"] = meta
    return sample


def rerendered_field_schema(source_fields: dict | None = None) -> dict:
    """Field -> description for the ``dataset.json`` sidecar.

    Starts from the source's descriptions so copied members keep their shapes, and
    restates the two that changed meaning.
    """
    schema = dict(source_fields or {})
    schema["image.npy"] = (
        "(T,H,W,3) uint8 -- RE-RENDERED from maze_layout + pose: no target border, "
        "no target spheres. Wall colours differ from the source (no seed to reproduce)."
    )
    if "depth.npy" in schema:
        schema["depth.npy"] = (
            "(T,H,W) float16 metric z-depth in cells (inf=sky) -- RECOMPUTED with no "
            "border mask, so the outer ring carries real geometry."
        )
    schema["cell_texture.npy"] = (
        "(n+2,n+2) uint8 texture index into json.textures; [1:-1,1:-1] aligns with maze_layout, "
        "outer ring = border wall. The only record of the seed-drawn wall colour."
    )
    schema["json"] = (
        "per-episode metadata (source_file, n_frames, image_hw, rerender, textures)"
    )
    return schema


def load_npy(blob: bytes) -> np.ndarray:
    """Read a ``.npy`` member's bytes into an array."""
    return np.load(io.BytesIO(blob), allow_pickle=False)
