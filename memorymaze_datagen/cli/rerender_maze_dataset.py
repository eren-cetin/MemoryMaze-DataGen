r"""Re-render a converted Memory Maze WebDataset without the target border or spheres.

Every frame carries a 2 px target-colour border and the goal spheres. The spheres
occlude real geometry, so removing either means re-rendering, not editing pixels.

No seed is recorded, so the maze is rebuilt from the layout observable itself
(:mod:`env.fixed_layout`). Geometry, poses and depth match; wall colours do not -- they
are redrawn per episode, and the floor rooms are recovered from the layout geometry.

The schema is unchanged -- same shard and member names -- so the output is a drop-in.
Size comes from gzipping each shard, which readers sniff transparently.

Configured with Hydra (configs/rerender_maze_dataset.yaml):

    uv run mmz-rerender input_dir=data/memory-maze-15x15/eval output_dir=out/eval_clean
    uv run mmz-rerender input_dir=... output_dir=... jobs=8 num_workers=16 worker_id=0

Parallel and resumable on the same terms as the other builders: present shards are
skipped, and ``num_workers``/``worker_id`` partition shards for a SLURM array.
"""

from __future__ import annotations

import json
import logging
import math
import tarfile
from collections import defaultdict
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from ..config import RenderConfig, merge, to_dict
from ..data.maze_zip import write_sidecar
from ..data.rerender_webdataset import load_npy, rerendered_field_schema, rerendered_sample_dict
from ..data.webdataset_io import write_sharded_dataset

log = logging.getLogger(__name__)

_CONF = str(Path(__file__).resolve().parents[2] / "configs")
_BASENAME = "shard-%06d.tar"

# Clear of build_retrieval's base_seed=1000: equal seeds give equal palettes across both paths.
_SEED_BASE = 1_000_000

# Warmed once per worker process, before any fixed layout is installed -- the pose fit
# builds throwaway envs and would otherwise inherit whichever layout is current.
_CALIBRATED: set[str] = set()


def _input_samples_per_shard(in_dir: Path) -> int:
    """Episodes per shard in the source dataset, read from its first shard.

    The output may be sharded differently, and assuming otherwise silently reads
    the wrong shard.
    """
    with tarfile.open(in_dir / (_BASENAME % 0)) as tf:
        return len({m.name.split(".", 1)[0] for m in tf if m.isfile()})


def _read_episodes(shard_path: str, keys: set[str]) -> dict[str, dict]:
    """Load ``{key: {member_name: bytes}}`` for ``keys`` from one input shard."""
    out: dict[str, dict] = defaultdict(dict)
    with tarfile.open(shard_path) as tf:
        for m in tf:
            if not m.isfile():
                continue
            key = m.name.split(".", 1)[0]
            if key in keys:
                out[key][m.name] = tf.extractfile(m).read()
    return out


def _rerender_episode(members, render, size, n_targets, with_depth, seed):
    """Re-render one episode's RGB, its depth when the source stored one, and its textures.

    Depth is recomputed rather than copied: the source masked a ring to match the
    painted border, and with the border gone that ring must carry real geometry.

    ``seed`` must vary per episode: it alone drives the wall-texture draw, so a constant one
    makes wall colour a function of maze position.

    Returns:
        ``(rgb, depth, textures)``; ``depth`` is None when not requested.
    """
    from ..env.fixed_layout import entity_layer_from_maze_layout, use_fixed_layout
    from ..env.maze_env import MazeEnv
    from ..env.pose import _pose_calibration
    from ..env.textures import cell_textures
    from ..render.depth import compute_zdepth_maps

    if not members:
        raise KeyError("episode not found in the source shard")

    key = next(iter(members)).split(".", 1)[0]  # members are keyed '<key>.<field>'
    field = lambda f: load_npy(members[f"{key}.{f}.npy"])  # noqa: E731
    layout, pos, dirs = field("maze_layout"), field("agent_pos"), field("agent_dir")

    if size not in _CALIBRATED:
        _pose_calibration(size)  # must precede the first fixed layout in this process
        _CALIBRATED.add(size)

    with use_fixed_layout(entity_layer_from_maze_layout(layout), n_targets):
        env = MazeEnv(size=size, seed=seed, render=render)
        obs = env.reset()  # exactly once: the arena regenerates on every reset
        if not (obs["maze_layout"] == layout).all():
            raise RuntimeError(f"{key}: rebuilt maze does not match the stored layout")

        textures = cell_textures(env)
        rgb = env.render_poses(pos, dirs)

    if not with_depth:
        return rgb, None, textures

    # border_px comes from render.show_borders (false here), so nothing is masked.
    h, w = rgb.shape[1], rgb.shape[2]
    depth = compute_zdepth_maps(layout, pos, dirs, render, height=h, width=w)
    return rgb, depth.detach().cpu().numpy().astype(np.float16), textures


def _build_rerendered_samples(indices, ctx):
    """Yield re-rendered WebDataset samples for the given global episode ``indices``.

    Runs inside a worker process (importable at module level for the ``spawn`` pool).
    Indices are grouped by input shard, so each source tar is opened once.
    """
    in_sps, in_dir = ctx["input_samples_per_shard"], ctx["input_dir"]
    render, size, n_targets = ctx["render"], ctx["size"], ctx["n_targets"]

    by_shard = defaultdict(list)
    for i in indices:
        by_shard[i // in_sps].append(i)

    for shard, idxs in sorted(by_shard.items()):
        keys = {f"{i:07d}" for i in idxs}
        episodes = _read_episodes(str(Path(in_dir) / (_BASENAME % shard)), keys)
        for i in idxs:
            key = f"{i:07d}"
            members = episodes[key]
            if not members:
                raise KeyError(f"episode {key} missing from input shard {shard}")

            has_depth = f"{key}.depth.npy" in members
            # Keyed on the global index, not a per-shard counter, so colours survive resharding.
            seed = _SEED_BASE + i
            rgb, depth, textures = _rerender_episode(
                members, render, size, n_targets, has_depth, seed=seed
            )
            cell_tex, tex_names, tex_kinds, tex_rgb = textures
            meta = json.loads(members[f"{key}.json"]) if f"{key}.json" in members else {}
            meta["rerender"] = {
                "source": str(in_dir),
                "show_borders": False,
                "show_targets": False,
                "wall_colour_seed": seed,
                "note": "RGB + depth re-rendered from maze_layout + pose; wall colours "
                        "redrawn per episode, so they differ from the source",
            }
            meta["textures"] = {
                "names": list(tex_names),
                "kinds": list(tex_kinds),
                "rgb": [list(c) for c in tex_rgb],
            }
            yield rerendered_sample_dict(key, members, rgb, meta, depth, cell_tex)


@hydra.main(version_base=None, config_path=_CONF, config_name="rerender_maze_dataset")
def main(cfg: DictConfig) -> None:
    """Re-render ``cfg.input_dir`` into ``cfg.output_dir`` without borders or targets."""
    OmegaConf.resolve(cfg)
    in_dir = Path(cfg.input_dir)
    src = json.loads((in_dir / "dataset.json").read_text())
    n_samples = int(cfg.n_samples) if cfg.get("n_samples") else int(src["n_samples"])
    sps = int(cfg.samples_per_shard)
    worker_id, num_workers = int(cfg.worker_id), int(cfg.num_workers)
    render = merge(RenderConfig, cfg.render)

    if render.show_borders or render.show_targets:
        raise SystemExit(
            "the whole point is a clean render: use render=noborder and show_targets=false"
        )

    ctx = {
        "input_dir": str(in_dir),
        "input_samples_per_shard": _input_samples_per_shard(in_dir),
        "render": render,
        "size": str(cfg.size),
        "n_targets": int(cfg.n_targets),
    }
    n_shards = math.ceil(n_samples / sps)
    log.info(
        "worker %d/%d: re-rendering %d episodes from %s -> %d shards @ %d/shard",
        worker_id, num_workers, n_samples, in_dir, n_shards, sps,
    )

    _, n_built, n_skipped, n_written = write_sharded_dataset(
        local_dir=cfg.output_dir,
        basename=_BASENAME,
        n_samples=n_samples,
        samples_per_shard=sps,
        build_samples=_build_rerendered_samples,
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

    if worker_id == 0:
        write_sidecar(None, None, cfg.output_dir, {
            "name": f"{src.get('name', 'memory-maze')}-rerendered",
            "format": "webdataset",
            "n_samples": n_samples,
            "shards": [_BASENAME % s for s in range(n_shards)],
            "fields": rerendered_field_schema(src.get("fields")),
            "source": {"dataset": str(in_dir), "of": src.get("source")},
            "compressed": bool(cfg.compress),
            "rerender": {
                "show_borders": False,
                "show_targets": False,
                "geometry": "rebuilt from maze_layout; poses copied verbatim",
                "wall_colours": f"redrawn per episode from seed={_SEED_BASE}+<episode index>; "
                                "the source palette is not reproducible (no seed recorded)",
                # Record the camera so the output is self-describing.
                "camera": to_dict(render.camera),
            },
        })
        log.info("wrote dataset.json to %s (%d samples, %d shards)",
                 cfg.output_dir, n_samples, n_shards)


if __name__ == "__main__":
    main()
