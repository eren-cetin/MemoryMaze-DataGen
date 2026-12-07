"""Write the agent's egocentric view at fixed points along a leg.

The stored frames are what the agent saw; sampling them at a regular stride and writing
one PNG each gives the first-person counterpart to the top-down map. The same indices
are handed to :func:`visulization.topdown_svg.topdown_svg`, which marks those points on
the map, so a frame can be traced back to where it was taken.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

# Colours for the three seen_mask codes. Teal/orange rather than green/red so the two that
# carry the meaning stay separable for colour-blind readers; the codes themselves are read
# from the episode's own json, which records them.
_MASK_COLORS = {"seen": (12, 133, 153), "unseen": (247, 103, 7), "no_geometry": (222, 226, 230)}
_DEFAULT_MASK_CODES = {"unseen": 0, "seen": 1, "no_geometry": 2}


LEGS = ("fwd", "turn", "bwd")


def save_frame(arr, path, size: int = 256):
    """Write one frame as a PNG, upscaled with nearest-neighbour.

    Stored frames are 64 px, so a smooth resize would blur the pixel grid; nearest keeps
    it crisp. A size that is not a clean multiple of the native side is ignored rather
    than resampled to something in between.
    """
    img = Image.fromarray(np.asarray(arr))
    if size > img.width and size % img.width == 0:
        img = img.resize((size, size), Image.NEAREST)

    img.save(path)
    return Path(path)


def locate_frames(episode: dict, indices) -> list[tuple[int, str, int]]:
    """Map whole-episode frame indices onto the leg that stores each one.

    The orbit viewer and a sample's json number frames across the whole episode (fwd,
    then turn, then bwd), but the shards store each leg as its own array.

    Args:
        episode: An episode dict from :func:`visulization.episodes.iter_episodes`.
        indices: Whole-episode frame indices.

    Returns:
        ``(index, leg, local)`` per requested frame, in the order given.

    Raises:
        IndexError: If an index falls outside the episode.
    """
    spans, at = [], 0
    for leg in LEGS:
        n = len(episode.get(leg, {}).get("agent_pos", ()))
        spans.append((leg, at, at + n))
        at += n

    out = []
    for i in indices:
        i = int(i)
        for leg, start, stop in spans:
            if start <= i < stop:
                out.append((i, leg, i - start))
                break
        else:
            raise IndexError(f"frame {i} is outside the episode's {at} frames")

    return out


def sample_indices(episode: dict, legs, stride: int) -> dict[str, list[int]]:
    """Frame indices at a regular ``stride`` within each leg, from its first frame."""
    if stride <= 0:
        return {}

    return {leg: list(range(0, len(episode[leg]["agent_pos"]), stride)) for leg in legs}


def mask_rgb(mask, codes) -> np.ndarray:
    """One seen_mask frame as an RGB image, coloured by what each code means.

    Shared with the export CLI, so both write the mask in the same colours.
    """
    out = np.zeros(mask.shape + (3,), dtype=np.uint8)
    for name, code in codes.items():
        out[mask == code] = _MASK_COLORS[name]

    return out


def write_frames(episode: dict, out_dir, samples: dict[str, list[int]], size: int = 256):
    """Write one PNG per sampled frame, named to match its marker on the map.

    Files land in ``out_dir`` as ``<leg>_<ordinal>_frame<index>.png``, where the ordinal
    counts the markers along that leg's path and the index is the frame's position within
    the leg. Frames are 64x64, so they are upscaled with nearest-neighbour: the pixel
    grid stays crisp instead of being blurred by a vector editor on import.

    Legs scored against the forward leg also get a ``..._seen.png``: the per-pixel mask of
    which surfaces in that view the forward leg had already observed. The forward leg
    itself is the reference -- its mask is 1 wherever there is geometry -- so it is skipped.

    Args:
        episode: An episode dict carrying ``image`` per leg (``iter_episodes(images=True)``).
        out_dir: Directory to write into; created if missing.
        samples: Frame indices per leg, from :func:`sample_indices`.
        size: Output pixel side; the native 64 px is kept if it is not a clean multiple.

    Returns:
        The paths written, in leg then frame order.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = episode.get("meta", {})
    codes = meta.get("seen_mask_codes", _DEFAULT_MASK_CODES)
    reference = meta.get("seen_mask_reference", "fwd")

    def save(arr, path):
        return save_frame(arr, path, size)

    written = []
    for leg, idx in samples.items():
        frames = np.asarray(episode[leg]["image"])
        mask = episode[leg].get("seen_mask") if leg != reference else None
        for ordinal, i in enumerate(idx, start=1):
            stem = f"{leg}_{ordinal:02d}_frame{i:04d}"
            written.append(save(frames[i], out / f"{stem}.png"))
            if mask is not None:
                written.append(save(mask_rgb(mask[i], codes), out / f"{stem}_seen.png"))

    return written
