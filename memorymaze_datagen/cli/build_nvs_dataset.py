"""Build a Memory Maze NVS (novel-view-synthesis) pair dataset as WebDataset shards.

Each sample is a ``(ctxt, tgt)`` trajectory **pair** on the same maze:

- ``ctxt`` -- a there-and-back reference episode (``rollout.rollout_episode``):
  the views the model conditions on.
- ``tgt`` -- a target camera path from ``nvs_method`` (``hard``: novel poses from
  ``planning.nvs_target``; ``jiggle``: a lateral offset from ``planning.jiggle``):
  the novel views to synthesize.

Both legs are rendered from explicit poses (``MazeEnv.render_poses``) so they are
visually consistent -- border-free egocentric RGB -- and each is paired with a
raycast metric depth map. Pairs are streamed as sharded ``nvs-%06d.tar`` via
``data.nvs_webdataset``.

Configured with Hydra (configs/build_nvs_dataset.yaml + configs/trajectory/). Local
generation (``remote=null``) is parallel and resumable -- shards are built across a
process pool and a killed run continues from the shards already on disk. Set
``remote=<host>`` to stream single-process to a cluster over SSH instead.

    uv run mmz-build-nvs                                            # local shards
    uv run mmz-build-nvs n_samples=5000 jobs=64 remote=null         # 64-way, resumable
    uv run mmz-build-nvs n_samples=100 nvs_method=jiggle nvs_method.amplitude=0.3
    uv run mmz-build-nvs remote=<host> remote_dir=<remote dir>      # SSH push
"""

import logging
import math
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from ..config import NVS_METHOD_SCHEMAS, RenderConfig, TrajectoryConfig, merge, to_dict
from ..data.maze_zip import write_sidecar
from ..data.nvs_webdataset import NVS_FIELD_SCHEMA, nvs_sample_dict
from ..data.webdataset_io import stream_shards, write_sharded_dataset
from ..env.maze_env import MazeEnv
from ..planning.jiggle import heading_jitter, jiggle_route, rotate_headings, tangent_headings
from ..planning.nvs_target import sample_hard_targets
from ..render.depth import compute_zdepth_maps
from ..rollout.episode import rollout_episode

log = logging.getLogger(__name__)

_CONF = str(Path(__file__).resolve().parents[2] / "configs")

# Below this per-frame base displacement (cells) the agent is braking/spinning in
# place, so the target inherits the context heading (the spin) rather than the
# tangent of its own path -- which there is dominated by the small lateral jiggle
# drift and would point sideways.
_MOVE_EPS = 0.05

_STUCK_KEYS = ("stuck", "stationary_frac", "jam_frac", "n_stuck_runs", "max_stuck_run")


def _depth(maze_layout, positions, directions, render):
    """Raycast metric z-depth (cells, ``inf`` = sky) for a pose track.

    border_px=0 because both legs are drawn by ``MazeEnv.render_poses``, which
    renders from physics and paints no target ring -- so there is nothing to mask
    and the outer pixels carry real geometry.
    """
    return (
        compute_zdepth_maps(
            maze_layout,
            np.asarray(positions, dtype=np.float32),
            np.asarray(directions, dtype=np.float32),
            render,
            border_px=0,
        )
        .cpu()
        .numpy()
        .astype(np.float32)
    )


def _target_headings(tgt_pos, base_pos, base_dir):
    """Headings for the jiggled path: tangent where the agent walks, else the spin.

    On the moving legs the target looks along its own (jiggled) path tangent, giving
    it a slightly different look direction from the context. The moving/stationary
    decision is made from the base agent's motion, not the target's: where the base is
    braking or spinning in place, the target inherits the context heading (`base_dir`,
    which is already spinning) -- otherwise the target's small lateral jiggle drift
    there would be read as motion and point the camera sideways.
    """
    tgt_pos = np.asarray(tgt_pos, dtype=np.float32)
    base_pos = np.asarray(base_pos, dtype=np.float32)
    base_dir = np.asarray(base_dir, dtype=np.float32)
    tan = np.asarray(tangent_headings(tgt_pos), dtype=np.float32)

    # Per-frame base displacement (0 prepended so frame 0 counts as stationary).
    bstep = np.concatenate([[0.0], np.linalg.norm(np.diff(base_pos, axis=0), axis=1)])
    moving = bstep > _MOVE_EPS
    out = np.where(moving[:, None], tan, base_dir).astype(np.float32)

    # Blend the moving<->spin switch: a hard jump from the tgt tangent to base_dir at a
    # leg/turn boundary would swing the camera in one frame, so smooth the heading
    # field over a short window and renormalise (a light slerp).
    k = 2
    pad = np.pad(out, ((k, k), (0, 0)), mode="edge")
    csum = np.vstack([np.zeros((1, 2)), np.cumsum(pad, axis=0)])
    out = (csum[2 * k + 1 :] - csum[: -(2 * k + 1)]) / (2 * k + 1)
    out /= np.linalg.norm(out, axis=1, keepdims=True).clip(min=1e-8)
    return out.astype(np.float32)


def _build_nvs_samples(indices, ctx):
    """Yield encoded WebDataset sample dicts for the given global sample ``indices``.

    Runs inside a worker process (must stay importable at module level for the
    ``spawn`` pool). ``ctx`` is a plain-dict config snapshot (see :func:`main`).
    Determinism is per index: sample ``i`` always uses ``seed = base_seed + i`` and
    RNGs derived only from it, so the bytes are independent of which worker builds
    which shard.

    The target sampling method is selected by ``ctx["nvs_method"]["method"]``
    (``hard`` | ``jiggle``); its remaining keys are the knobs for that method.
    """
    traj = ctx["trajectory"]
    render = ctx["render"]
    nm = ctx["nvs_method"]
    method = str(nm.method)
    base_seed = int(ctx["base_seed"])
    seed_offset = int(ctx["seed_offset"])
    include_depth = bool(ctx["include_depth"])
    for i in indices:
        seed = base_seed + i
        ep = rollout_episode(seed, traj, render)
        maze_layout = ep["maze_layout"]
        base_pos = np.asarray(ep["agent_pos"], dtype=np.float32)
        base_dir = np.asarray(ep["agent_dir"], dtype=np.float32)

        # The target RNG is seeded distinctly from the rollout so it does not track it.
        rng = np.random.default_rng([seed, seed_offset])
        if method == "hard":
            # Per-frame hardest feasible + synthesizable target view (planning.nvs_target).
            tp, td = sample_hard_targets(maze_layout, base_pos, base_dir, rng, nm)
            tgt_pos = tp.astype(np.float32)
            tgt_dir = td.astype(np.float32)
        else:
            # Jiggle the camera path laterally; derive its per-frame headings.
            tgt_pos = np.asarray(
                jiggle_route(base_pos, maze_layout, rng, nm),
                dtype=np.float32,
            )
            tgt_dir = _target_headings(tgt_pos, base_pos, base_dir)

            # Smooth per-frame yaw wander on top of the forward-looking headings.
            yaw_max = float(nm.yaw)
            if yaw_max > 0.0:
                yaw_rng = np.random.default_rng([seed, seed_offset + 101])
                yaw = heading_jitter(len(tgt_dir), yaw_rng, order=nm.yaw_order, max_rad=yaw_max)
                tgt_dir = rotate_headings(tgt_dir, yaw).astype(np.float32)

        # Render both legs from poses -> border-free, mutually consistent RGB. The
        # maze is fixed by the seed, so a fresh env reproduces the same layout.
        env = MazeEnv(size=traj.size, seed=seed, render=render)
        env.reset()
        ctxt = {
            "rgb": env.render_poses(base_pos, base_dir),
            "agent_pos": base_pos,
            "agent_dir": base_dir,
            "maze_layout": maze_layout,
        }
        tgt = {
            "rgb": env.render_poses(tgt_pos, tgt_dir),
            "agent_pos": tgt_pos,
            "agent_dir": tgt_dir,
            "maze_layout": maze_layout,
        }
        if include_depth:
            ctxt["depth"] = _depth(maze_layout, base_pos, base_dir, render)
            tgt["depth"] = _depth(maze_layout, tgt_pos, tgt_dir, render)

        meta = {
            "seed": int(seed),
            "n_frames": int(ctxt["rgb"].shape[0]),
            # Same forward | turn | return split as the base there-and-back episode.
            "n_forward": ep["n_forward"],
            "n_turn": ep["n_turn"],
            "n_return": ep["n_return"],
            "image_hw": list(ctxt["rgb"].shape[1:3]),
            "depth_units": "cells",
            "depth_sky_value": "inf",
            "seed_offset": seed_offset,
            # The selected method plus all its knobs (method: hard | jiggle).
            "nvs_method": to_dict(nm),
            "stuck": {k: ep["stuck"][k] for k in _STUCK_KEYS if k in ep["stuck"]},
        }
        yield nvs_sample_dict(f"{i:06d}", ctxt, tgt, meta, include_depth)


_BASENAME = "nvs-%06d.tar"


@hydra.main(version_base=None, config_path=_CONF, config_name="build_nvs_dataset")
def main(cfg: DictConfig) -> None:
    """Generate ``n_samples`` NVS pairs as WebDataset shards.

    Locally (``remote=null``) the shards are generated in parallel and resumably via
    :func:`data.webdataset_io.write_sharded_dataset` -- set ``jobs`` to the CPU count
    and rerun the same command to continue a killed run. With ``remote`` set the shards
    are streamed to the host over SSH in a single process (parallel + SSH is rejected;
    write to a shared filesystem instead).
    """
    OmegaConf.resolve(cfg)
    traj = merge(TrajectoryConfig, cfg.trajectory)
    render = merge(RenderConfig, cfg.render)
    # The two methods have disjoint knobs, so the schema is picked by method.
    nm = merge(NVS_METHOD_SCHEMAS[str(cfg.nvs_method.method)], cfg.nvs_method)
    n_samples = int(cfg.n_samples)
    sps = int(cfg.samples_per_shard)
    jobs, num_workers, worker_id = int(cfg.jobs), int(cfg.num_workers), int(cfg.worker_id)

    # Config snapshot handed to the (possibly spawned) workers -- plain, picklable data.
    ctx = {
        "trajectory": traj,
        "render": render,
        "nvs_method": nm,
        "base_seed": int(cfg.base_seed),
        "seed_offset": int(cfg.seed_offset),
        "include_depth": bool(cfg.get("include_depth", True)),
    }
    n_shards = math.ceil(n_samples / sps)

    if cfg.remote:
        if jobs > 1 or num_workers > 1:
            raise ValueError(
                "parallel generation writes to a shared filesystem, not over SSH; "
                "set remote=null and point local_dir at the (scratch) output dir"
            )

        dest, _ = stream_shards(
            cfg.remote, cfg.remote_dir, cfg.local_dir, _BASENAME,
            _build_nvs_samples(range(n_samples), ctx), maxcount=sps,
            compress=bool(cfg.compress),
        )
    else:
        dest = cfg.local_dir
        _, n_built, n_skipped, _ = write_sharded_dataset(
            local_dir=cfg.local_dir, basename=_BASENAME,
            n_samples=n_samples, samples_per_shard=sps,
            build_samples=_build_nvs_samples, ctx=ctx,
            jobs=jobs, num_workers=num_workers, worker_id=worker_id,
            overwrite=bool(cfg.get("overwrite", False)), verify=bool(cfg.get("verify", False)),
            compress=bool(cfg.compress),
        )
        present = sum((Path(cfg.local_dir) / (_BASENAME % s)).exists() for s in range(n_shards))
        log.info("NVS shards: %d built, %d skipped; %d/%d present on disk",
                 n_built, n_skipped, present, n_shards)

    # The manifest lists every deterministic shard name; one worker writes it (array
    # tasks share the same dataset, so only worker 0 does, avoiding concurrent writes).
    if worker_id == 0:
        write_sidecar(cfg.remote, cfg.remote_dir, cfg.local_dir, {
            "name": "memory-maze-nvs-pairs",
            "format": "nvs_webdataset",
            "n_samples": n_samples,
            "shards": [_BASENAME % s for s in range(n_shards)],
            "fields": NVS_FIELD_SCHEMA,
            "trajectory": to_dict(traj),
            "render": to_dict(render),
            "nvs_method": to_dict(nm),
        })
        log.info("wrote NVS dataset.json to %s (%d pairs, %d shards)", dest, n_samples, n_shards)


if __name__ == "__main__":
    main()
