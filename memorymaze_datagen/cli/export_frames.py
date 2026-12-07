"""Write the agent's stored view at chosen frame indices as PNGs.

For pulling specific frames out of a built dataset -- the ones noted while scrubbing the
orbit viewer, say -- rather than the regular stride ``mmz-render-svg`` samples. Indices
are whole-episode, counting fwd then turn then bwd, which is how the viewer and a
sample's own json number them; the leg each one lives in is worked out for you.

These are the frames as stored, upscaled nearest-neighbour: the ground truth the dataset
carries, not a re-render. They are therefore limited to the resolution the dataset was
built at (64 px for the retrieval sets).

    uv run mmz-export-frames dataset=<shard dir> frames=[105,278,322]
    uv run mmz-export-frames dataset=<dir> key=train-000000-000000 frames=[545,779] size=512
"""

import logging
from pathlib import Path

import hydra
import numpy as np
from hydra.utils import to_absolute_path
from omegaconf import DictConfig

from ..visulization.episodes import iter_episodes
from ..visulization.frames import locate_frames, mask_rgb, save_frame

_CONF = str(Path(__file__).resolve().parents[2] / "configs")
log = logging.getLogger(__name__)


def _pick_episode(dataset: Path, key: str | None, needs_images: bool):
    """The requested episode, or the first one when no key is given.

    Frames are two orders of magnitude larger than everything else in a sample, so they
    are only read once the episode is known to be the one asked for.
    """
    keys = []
    for ep in iter_episodes(dataset, images=needs_images):
        if key is None or ep["key"] == key:
            return ep

        keys.append(ep["key"])

    raise SystemExit(
        f"no episode {key!r} in {dataset}" + (f"; found {', '.join(keys[:10])}" if keys else "")
    )


@hydra.main(version_base=None, config_path=_CONF, config_name="export_frames")
def main(cfg: DictConfig) -> None:
    """Write one PNG per requested frame index."""
    # hydra.job.chdir moves cwd into the run dir, so the dataset resolves against the
    # directory the command was typed in; the PNGs stay in the run dir.
    dataset = Path(to_absolute_path(cfg.dataset))
    wanted = [int(i) for i in cfg.frames]
    if not wanted:
        raise SystemExit("nothing to do: pass frames=[105,278,...]")

    episode = _pick_episode(dataset, cfg.key, needs_images=True)
    meta = episode.get("meta", {})
    try:
        located = locate_frames(episode, wanted)
    except IndexError as e:
        raise SystemExit(f"{e} (episode {episode['key']})") from e

    out_dir = Path(cfg.out_dir) if cfg.out_dir else Path.cwd()
    out_dir.mkdir(parents=True, exist_ok=True)
    codes = meta.get("seen_mask_codes")
    reference = meta.get("seen_mask_reference", "fwd")

    for index, leg, local in located:
        # The global index leads the name so the files sort into the order asked for,
        # with the leg and its own index kept for tracing back into the shard.
        stem = f"frame{index:04d}_{leg}{local:04d}"
        save_frame(episode[leg]["image"][local], out_dir / f"{stem}.png", int(cfg.size))
        mask = episode[leg].get("seen_mask") if leg != reference else None
        if mask is not None and codes:
            save_frame(mask_rgb(np.asarray(mask[local]), codes),
                       out_dir / f"{stem}_seen.png", int(cfg.size))

    per_leg = {leg: sum(1 for _, ln, _ in located if ln == leg) for _, leg, _ in located}
    log.info("wrote %d frame(s) of %s to %s\t(%s)", len(located), episode["key"],
             out_dir.resolve(), ", ".join(f"{n} {leg}" for leg, n in per_leg.items()))


if __name__ == "__main__":
    main()
