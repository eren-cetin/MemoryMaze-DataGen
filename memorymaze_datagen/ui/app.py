"""FastAPI server backing the browser-based trajectory authoring UI.

Serves a single-page canvas app and three JSON endpoints:

- ``POST /api/maze``    -- build a maze from a seed; return its layout + spawn.
- ``POST /api/rollout`` -- walk the drawn waypoints; return a preview MP4 + stats.
- ``POST /api/save``    -- append the last rollout to a WebDataset shard.

The rollout and rendering both drive MuJoCo, so the endpoints are ``async def``
(they run on uvicorn's main thread, where the GLFW render backend must live).
This is a single-user local tool: blocking the loop for the duration of one
rollout is fine, and rolled-out episodes are cached in memory by token so
``/api/save`` never has to recompute them.

    uv run mmz-ui               # http://127.0.0.1:8000
"""

import base64
import logging
import math
import os
import random
import tarfile
import tempfile
import uuid
from pathlib import Path

import hydra
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel

from ..config import RenderConfig, TrajectoryConfig, merge, to_dict
from ..data.maze_zip import write_sidecar
from ..data.retrieval_webdataset import retrieval_fields, retrieval_sample_dict
from ..data.webdataset_io import append_sample
from ..env.maze_env import MazeEnv, builder_for
from ..env.textures import cell_textures
from ..planning.route import plan_route
from ..render.video import journey_triptych, write_video
from ..rollout.route import rollout_route
from .tunnel import _log_access

log = logging.getLogger(__name__)

_CONF = str(Path(__file__).resolve().parents[2] / "configs")
_STATIC = Path(__file__).resolve().parent / "static"

# End-to-end calibration for sizing a procedural tour to a target n_forward: the
# rollout covers ~4.4-4.6 frames per path cell, and the spline/string-pull fit
# shortens the routed cell count a little. This effective rate is set slightly
# above both so the planned path is a touch shorter than n_forward frames walk.
_FRAMES_PER_CELL = 4.5

# The legs layout's naming, as build_retrieval_dataset uses it: `train-*.tar` with
# bare-digit keys, against `shard-*.tar` with `r%06d` keys for flat. In this repo the
# filename is the layout signal -- mmz-verify-sample globs `shard-*.tar` and reads flat
# members -- so writing legs under the flat name would quietly break that tool.
_SHARD_BASENAME = "train-%06d.tar"
_SHARD_GLOB = "train-*.tar"

app = FastAPI(title="Memory Maze Trajectory Studio")

# Server settings, resolved from configs/ui.yaml by run(). Module-level defaults
# keep the ASGI app usable standalone (e.g. `uvicorn ...ui.app:app`) too.
CFG: dict = {
    "out_dir": "ui_dataset",
    "shard_size": 256,
    "include_depth": True,
    "png_dir": "ui_snapshots",
    "size": "15x15",
}

# The trajectory and render defaults the server was started with; run() replaces
# them from configs/ui.yaml. Held as module state so the ASGI app still works
# standalone (`uvicorn ...ui.app:app`) and under TestClient, where Hydra never runs.
SERVER_TRAJ = merge(TrajectoryConfig)
SERVER_RENDER = merge(RenderConfig)

# Rolled-out episodes kept in RAM so Save reuses the exact preview episode
# instead of re-rolling (which could differ if any knob changed meanwhile).
_EPISODES: dict[str, dict] = {}


class MazeRequest(BaseModel):
    """Request a maze layout; ``seed`` null draws a fresh random one."""

    seed: int | None = None
    size: str | None = None  # '<n>x<n>' inner cells; null -> the server default


class RolloutRequest(BaseModel):
    """A drawn path to walk: ``waypoints`` are ``[x, y]`` in cell units.

    The motion knobs default to the shipped trajectory config so the browser and
    the dataset builders agree. ``smooth_clearance`` is the deliberate exception:
    it stays None because a drawn stroke is followed as-is, and setting it would
    round every corner the user drew.
    """

    seed: int
    size: str | None = None  # must match the maze the waypoints were drawn on
    waypoints: list[list[float]]
    back_waypoints: list[list[float]] | None = None  # the return stroke, if one was drawn
    max_frames: int = 1500
    target_frames: int | None = None  # exact frame count (extends past the path end)
    advance_radius: float = SERVER_TRAJ.advance_radius
    turn_thresh: float = SERVER_TRAJ.turn_thresh
    smooth_clearance: float | None = None  # see the note above: not the traj default
    round_iters: int = SERVER_TRAJ.round_iters
    unwedge: bool = SERVER_TRAJ.unwedge
    show_borders: bool | None = None  # null -> the server default
    resolution: int | None = None  # null -> the server default


class SaveRequest(BaseModel):
    """Append a cached rollout (by token) to the WebDataset shards.

    ``out_dir`` / ``include_depth`` fall back to the server config when null.
    """

    token: str
    out_dir: str | None = None
    include_depth: bool | None = None


class SavePngRequest(BaseModel):
    """Write the drawboard image; ``png`` is a data URL or bare base64 PNG."""

    png: str
    out_dir: str | None = None
    seed: int | None = None


class ProceduralRequest(BaseModel):
    """Plan a procedural tour on the maze for ``seed`` (the planning.tour knobs)."""

    seed: int
    size: str | None = None  # must match the maze on the board
    method: str = "tour"  # "tour" (BFS + string-pull) | "spline_qp" (corridor QP)
    n_forward: int | None = None  # target forward frames (== the episode's n_forward)
    min_cells: int = 60
    policy: str = "targets"  # "targets" (tour the goals) | "coverage" (sweep unvisited cells)
    temperature: float = 3.0
    detour_prob: float = 0.35
    jitter: float = 0.3
    smooth_clearance: float | None = 0.4
    round_iters: int = 2
    margin: float = 0.3  # spline_qp: corridor wall clearance (cells)


def _resolve_size(size: str | None) -> str:
    """Validate a requested maze size, falling back to the server default.

    Every endpoint that touches a maze goes through here so a bad size fails as
    a 422 with the reason (odd/square/minimum) rather than a 500 from deep
    inside the env build. Validation reuses the builder resolution itself, so
    the UI accepts exactly the sizes the dataset builders accept.
    """
    size = size or CFG["size"]
    try:
        builder_for(size)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    return size


def _render_overrides(show_borders, resolution) -> dict:
    """Per-request render overrides; a null field means "keep the server default".

    show_targets is deliberately absent: burying the spheres is an install-once
    global patch, so it can only be chosen per run (configs/ui.yaml), not per
    request -- a per-request toggle would silently stick after the first env.
    """
    overrides = {}
    if show_borders is not None:
        overrides["show_borders"] = bool(show_borders)
    if resolution is not None:
        overrides["resolution"] = int(resolution)

    return overrides


def _shard_episode_counts(out_dir: Path) -> int:
    """Total episodes already saved across all ``train-*.tar`` shards.

    WebDataset groups a tar's members by the key before the first dot, so the episode
    count is the number of distinct such prefixes -- not the member count, since each
    episode contributes one member per field.
    """
    total = 0
    for tp in sorted(out_dir.glob(_SHARD_GLOB)):
        with tarfile.open(tp) as tf:
            total += len({m.name.split(".", 1)[0] for m in tf.getmembers() if m.isfile()})

    return total


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    """Serve the single-page canvas app."""
    return (_STATIC / "index.html").read_text()


@app.get("/api/config")
async def api_config() -> dict:
    """Expose the server defaults so the frontend can prefill its Save fields."""
    return {
        "out_dir": CFG["out_dir"],
        "shard_size": CFG["shard_size"],
        "include_depth": CFG["include_depth"],
        "png_dir": CFG["png_dir"],
        "size": CFG["size"],
        "show_borders": bool(SERVER_RENDER.show_borders),
        "show_targets": bool(SERVER_RENDER.show_targets),
        "resolution": int(SERVER_RENDER.resolution),
        "fps": int(SERVER_RENDER.video.fps),
    }


@app.post("/api/maze")
async def api_maze(req: MazeRequest) -> dict:
    """Build a maze from ``seed`` (random if null) and return its layout + spawn."""
    seed = req.seed if req.seed is not None else random.randrange(1_000_000)
    size = _resolve_size(req.size)
    env = MazeEnv(size=size, seed=seed, render=SERVER_RENDER)
    obs = env.reset()
    layout = np.asarray(obs["maze_layout"], dtype=int)
    spawn = np.asarray(obs["agent_pos"], dtype=float)
    heading = np.asarray(obs["agent_dir"], dtype=float)
    # The seed-drawn wall and floor colours, so the board shows the maze the agent
    # actually sees. Same {grid, names, kinds, rgb} the shards store under
    # json.textures, so the board and the top-down figures read one source.
    cell_tex, tex_names, tex_kinds, tex_rgb = cell_textures(env)
    return {
        "seed": int(seed),
        # Echoed back so the frontend sends the size of the maze actually on the
        # board with every later call, not whatever the size box now reads.
        "size": size,
        "layout": layout.tolist(),  # (rows, cols): 1=floor, 0=wall
        "rows": int(layout.shape[0]),
        "cols": int(layout.shape[1]),
        "spawn": [float(spawn[0]), float(spawn[1])],  # (x=col, y=row) in cells
        "heading": [float(heading[0]), float(heading[1])],
        # (n+2, n+2): grid[r+1][c+1] is layout[r][c], the outer ring is the border wall.
        "cell_texture": np.asarray(cell_tex, dtype=int).tolist(),
        "textures": {
            "names": list(tex_names),
            "kinds": list(tex_kinds),
            "rgb": [[int(v) for v in c] for c in tex_rgb],
        },
    }


@app.post("/api/procedural")
async def api_procedural(req: ProceduralRequest) -> dict:
    """Plan a procedural tour (planning.tour) on the maze and return its waypoints.

    Uses the same diverse subgoal tour + corridor-cut smoothing the dataset
    builder uses, so the UI can seed a layer with a machine-generated trajectory.
    The tour RNG is randomised per call so repeated clicks give fresh variants on
    the same maze. The leading spawn-cell waypoint is dropped -- the UI prepends
    the true spawn at rollout time.
    """
    env = MazeEnv(size=_resolve_size(req.size), seed=req.seed, render=SERVER_RENDER)
    obs = env.reset()
    rng = np.random.default_rng(random.randrange(1_000_000))
    # Size the tour so its length matches the requested frame count: an n_forward
    # frame walk covers ~n_forward / _FRAMES_PER_CELL cells, so the planned path is
    # about as long as the rollout actually traverses (small overhang, not ~2x).
    min_cells = req.min_cells
    if req.n_forward is not None:
        min_cells = max(20, math.ceil(int(req.n_forward) / _FRAMES_PER_CELL))

    # Shared with the dataset builder's forward leg (planning.route.plan_route).
    try:
        route = plan_route(
            obs,
            method=req.method,
            min_cells=min_cells,
            rng=rng,
            tour_temperature=req.temperature,
            tour_detour_prob=req.detour_prob,
            tour_policy=req.policy,
            waypoint_jitter=req.jitter,
            smooth_clearance=req.smooth_clearance,
            round_iters=req.round_iters,
            qp_margin=req.margin,
        )
    except (RuntimeError, ValueError) as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    # route[0] is the start; drop it -- the UI prepends the true spawn at rollout.
    pts = [[float(p[0]), float(p[1])] for p in route[1:]]
    return {"waypoints": pts, "n_waypoints": len(pts), "n_forward": req.n_forward}


@app.post("/api/rollout")
async def api_rollout(req: RolloutRequest) -> dict:
    """Walk the drawn waypoints, render the journey video, and cache the episode."""
    if len(req.waypoints) < 1:
        raise HTTPException(status_code=400, detail="draw a path first (no waypoints)")

    # size is threaded explicitly: without it the walk would run in a 15x15 while
    # the board showed a different maze, so the drawn waypoints would be validated
    # against one layout and walked in another.
    traj = merge(
        SERVER_TRAJ,
        {
            "size": _resolve_size(req.size),
            "advance_radius": req.advance_radius,
            "turn_thresh": req.turn_thresh,
            "smooth_clearance": req.smooth_clearance,
            "round_iters": req.round_iters,
            "unwedge": req.unwedge,
        },
    )
    render = merge(SERVER_RENDER, _render_overrides(req.show_borders, req.resolution))
    ep = rollout_route(
        req.seed,
        req.waypoints,
        traj,
        render,
        max_frames=req.max_frames,
        target_frames=req.target_frames,
        back_waypoints=req.back_waypoints,
    )

    # Render the RGB | depth | top-down journey to an MP4 (imageio needs a real
    # file path), then hand it to the browser as a base64 data URL.
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
        tmp = tf.name
    try:
        write_video(tmp, journey_triptych(ep, render.video.depth_vis_max), fps=render.video.fps)
        video_b64 = base64.b64encode(Path(tmp).read_bytes()).decode()
    finally:
        os.unlink(tmp)

    token = uuid.uuid4().hex
    _EPISODES[token] = ep
    return {
        "token": token,
        "n_frames": int(ep["rgb"].shape[0]),
        "n_forward": int(ep["n_forward"]),
        "n_return": int(ep["n_return"]),
        "n_waypoints": len(req.waypoints),
        "stuck": ep["stuck"]["stuck"],
        "stationary_frac": ep["stuck"]["stationary_frac"],
        "video": f"data:video/mp4;base64,{video_b64}",
    }


@app.post("/api/save")
async def api_save(req: SaveRequest) -> dict:
    """Append the cached episode to a sharded WebDataset in the legs retrieval layout.

    Writes what ``mmz-build-retrieval`` writes (legs layout, bare ``%06d`` key in
    ``train-{:06d}.tar``), so hand-authored episodes read through the same loader.
    ``n_turn`` is always 0; a layer without a return leg also has ``n_return`` 0, and
    every leg member is still written (zero-length), since the reader loads all three.
    ``out_dir`` / ``include_depth`` default to the server config.
    """
    ep = _EPISODES.get(req.token)
    if ep is None:
        raise HTTPException(status_code=404, detail="unknown token (roll out again)")

    out_dir = Path(req.out_dir if req.out_dir else CFG["out_dir"])
    include_depth = CFG["include_depth"] if req.include_depth is None else req.include_depth
    shard_size = int(CFG["shard_size"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Global episode index -> shard file; a new shard opens when the current one
    # fills (index divisible by shard_size). Append is O(new member), not O(shard).
    idx = _shard_episode_counts(out_dir)
    shard = idx // shard_size
    tar_path = out_dir / (_SHARD_BASENAME % shard)
    # Bare digits: the builder reserves the `r%06d` keyspace for the flat layout and
    # uses plain `%06d` for legs, which is what the retrieval sets on disk carry.
    append_sample(
        tar_path, retrieval_sample_dict(f"{idx:06d}", ep, include_depth, layout="legs")
    )

    shards = sorted(p.name for p in out_dir.glob(_SHARD_GLOB))
    write_sidecar(
        None,
        None,
        out_dir,
        {
            "name": "memory-maze-ui-authored",
            "format": "webdataset",
            "layout": "legs",
            "n_samples": idx + 1,
            "shards": shards,
            # seen_mask is never stored here: computing it needs the reprojection pass
            # render.visibility does, which the hand-drawn rollout path does not run.
            "fields": retrieval_fields(include_depth, include_seen_mask=False, flat=False),
            # The server defaults the board was opened with. A per-request override
            # (resolution, show_borders, the motion knobs) is not reflected here.
            "trajectory": to_dict(SERVER_TRAJ),
            "render": to_dict(SERVER_RENDER),
            "source": "ui",
        },
    )

    log.info(
        "saved episode %06d to %s (N=%d M=%d; now %d episodes, %d shards)",
        idx, tar_path, ep["n_forward"], ep["n_return"], idx + 1, len(shards),
    )

    return {
        "path": str(tar_path),
        "shard": shard,
        "index": idx,
        "n_episodes": idx + 1,
        "n_shards": len(shards),
    }


@app.post("/api/save_png")
async def api_save_png(req: SavePngRequest) -> dict:
    """Write the drawboard PNG to the snapshot dir as ``maze_<seed>_NNN.png``."""
    out_dir = Path(req.out_dir if req.out_dir else CFG["png_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Accept either a full data URL ("data:image/png;base64,...") or bare base64.
    raw = base64.b64decode(req.png.split(",", 1)[-1])

    stem = f"maze_{req.seed}" if req.seed is not None else "maze"
    i = 0
    while (out_dir / f"{stem}_{i:03d}.png").exists():
        i += 1

    path = out_dir / f"{stem}_{i:03d}.png"
    path.write_bytes(raw)
    log.info("saved board png -> %s (%d bytes)", path, len(raw))
    return {"path": str(path)}


@hydra.main(version_base=None, config_path=_CONF, config_name="ui")
def run(cfg: DictConfig) -> None:
    """Launch the UI server (the ``mmz-ui`` console script)."""
    import uvicorn

    OmegaConf.resolve(cfg)  # resolve interpolations

    global SERVER_RENDER
    CFG.update(
        out_dir=str(cfg.out_dir),
        shard_size=int(cfg.shard_size),
        include_depth=bool(cfg.include_depth),
        png_dir=str(cfg.png_dir),
        size=str(cfg.size),
    )
    SERVER_RENDER = merge(RenderConfig, cfg.render)
    _log_access(str(cfg.host), int(cfg.port), "Memory Maze Trajectory Studio")
    uvicorn.run(app, host=str(cfg.host), port=int(cfg.port), log_level="info")


if __name__ == "__main__":
    run()
