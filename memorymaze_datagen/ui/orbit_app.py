"""FastAPI server for inspecting dataset episodes from an elevated, tilted-down view.

The trajectory studio (:mod:`ui.app`) draws paths on a 2D board and renders what the
agent sees. This one does the opposite: it renders the maze from outside, with a free
camera orbiting above it, so an episode can be looked at as a scene rather than a
first-person video. The pixels are MuJoCo's own (see :mod:`render.orbit`), so a figure
made here carries the same wall textures as the dataset's egocentric frames.

Episodes are read from built WebDataset shards, and the env is rebuilt from the stored
seed -- verified against the shard's own ``maze_layout`` -- so the scene on screen is
the one the episode was recorded in.

Runs as its own process, separate from ``mmz-ui``: MuJoCo must stay on uvicorn's main
thread (see :mod:`ui.app`).

    uv run mmz-orbit-ui dataset=<shard dir>   # http://127.0.0.1:8001
"""

import base64
import html
import io
import json
import logging
from pathlib import Path

import hydra
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from pydantic import BaseModel

from ..config import RenderConfig, merge
from ..env.fixed_layout import entity_layer_from_maze_layout, use_fixed_layout
from ..env.maze_env import MazeEnv
from ..env.patches import ensure_offscreen_framebuffer
from ..env.pose import _pose_calibration
from ..render import orbit
from ..visulization.episodes import iter_episodes, shard_paths
from ..visulization.topdown_svg import topdown_svg
from .tunnel import _log_access

log = logging.getLogger(__name__)

_CONF = str(Path(__file__).resolve().parents[2] / "configs")
_STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Memory Maze Orbit Viewer")

# Server settings, resolved from configs/orbit_ui.yaml by run(). Module-level defaults
# keep the ASGI app usable standalone and under TestClient, where Hydra never runs.
CFG: dict = {
    "dataset": "",
    "out_dir": "orbit_figures",
    "view_px": 640,
    "figure_px": 1024,
    "max_px": 1024,
    "jpeg_quality": 85,
    "path_budget": 600,
    "list_limit": 200,
    "topdown_line_width": 0.12,
}

SERVER_RENDER = merge(RenderConfig)

# One built env at a time. Rebuilding costs ~1 s and nothing about the maze changes
# while orbiting, so caching it is what makes a drag feel like a drag rather than a
# slideshow -- every render after the first is just a camera move.
_ENV: dict = {"key": None, "env": None, "renderer": None, "n": None}

# Episode pose arrays by token; kilobytes each, since the frames stay in the tar.
_EPISODES: dict[str, dict] = {}


class DatasetRequest(BaseModel):
    """Point the viewer at a different shard directory."""

    dataset: str


class EpisodeRequest(BaseModel):
    """Select an episode by its index in the dataset listing."""

    index: int = 0


class ViewModel(BaseModel):
    """A free-camera pose. Angles in degrees; elevation is negative looking down."""

    lookat: list[float] = [0.0, 0.0, 0.0]
    distance: float = 40.0
    azimuth: float = 90.0
    elevation: float = -45.0
    fovy: float = orbit.DEFAULT_FOVY_DEG


class RenderRequest(BaseModel):
    """Render one frame of the selected episode from ``view``."""

    token: str
    view: ViewModel
    px: int = 512
    frame: int | None = None  # null -> no agent marker
    show_path: bool = True
    show_line: bool = False  # the continuous line; independent of the beads above
    show_agent: bool = True
    show_walker: bool = True
    path_stride: int = 1
    cameras: list[int] = []  # frames pinned as cameras, coloured by their order here
    quality: int = 85


class FrameViewRequest(BaseModel):
    """Render what the agent itself saw at one frame."""

    token: str
    frame: int = 0
    px: int = 256


class SaveRequest(BaseModel):
    """Write a full-resolution PNG still of the current view."""

    token: str
    view: ViewModel
    px: int = 1024
    frame: int | None = None
    show_path: bool = True
    show_line: bool = False
    show_agent: bool = True
    show_walker: bool = True
    path_stride: int = 1
    cameras: list[int] = []
    out_dir: str | None = None


def _episode_list() -> list[dict]:
    """Index the dataset's episodes (poses only -- the frames stay in the tar)."""
    if not CFG["dataset"]:
        raise HTTPException(status_code=422, detail="no dataset configured (set dataset=...)")

    out = []
    for ep in iter_episodes(CFG["dataset"], limit=int(CFG["list_limit"])):
        meta = ep["meta"]
        out.append({
            "key": ep["key"],
            "seed": meta.get("seed"),
            "n_frames": meta.get("n_frames"),
            "size": int(np.asarray(ep["maze_layout"]).shape[0]),
        })

    if not out:
        raise HTTPException(status_code=422, detail=f"no episodes found in {CFG['dataset']}")

    return out


def _load_episode(index: int) -> dict:
    """Read one episode and flatten its legs onto a single frame axis."""
    episodes = list(iter_episodes(CFG["dataset"], limit=index + 1))
    if index < 0 or index >= len(episodes):
        raise HTTPException(status_code=422, detail=f"episode {index} out of range")

    ep = episodes[index]
    # The frame slider spans the whole episode, so the legs are concatenated back in
    # order; a forward-only episode simply contributes nothing for turn and bwd.
    legs = [leg for leg in ("fwd", "turn", "bwd") if len(ep[leg].get("agent_pos", ()))]
    pos = [ep[leg]["agent_pos"] for leg in legs]
    dirs = [ep[leg]["agent_dir"] for leg in legs]
    if not pos:
        raise HTTPException(status_code=422, detail=f"episode {ep['key']} carries no poses")

    # Where each leg lands on the concatenated axis. The concatenation above skips empty
    # legs, so the spans are accumulated from the same list rather than from the meta
    # counts -- a shard whose json disagrees with its arrays would otherwise mislabel.
    spans, at = [], 0
    for name in legs:
        n = len(ep[name]["agent_pos"])
        spans.append({"name": name, "start": at, "stop": at + n})
        at += n

    return {
        "key": ep["key"],
        "meta": ep["meta"],
        "legs": spans,
        "maze_layout": np.asarray(ep["maze_layout"], dtype=np.uint8),
        "agent_pos": np.concatenate(pos).astype(float),
        "agent_dir": np.concatenate(dirs).astype(float),
        # The reader's own dict, kept whole for topdown_svg: it needs the per-leg poses
        # and cell_texture, both of which the flattening above drops. It carries no
        # frames, so this costs kilobytes.
        "raw": ep,
    }


def _build_env(episode: dict):
    """Rebuild the episode's env, preferring its seed and checking the result.

    The stored ``seed`` regenerates the maze and its wall textures exactly, so it is the
    first choice. A dataset that was re-rendered from a layout carries no usable seed (or
    one that no longer reproduces it), so the stored ``maze_layout`` is replayed through
    ``use_fixed_layout`` instead -- the same recipe ``mmz-rerender`` uses.

    Returns:
        ``(env, source)`` where ``source`` is ``"seed"`` or ``"fixed_layout"``.
    """
    layout = episode["maze_layout"]
    n = int(layout.shape[0])
    size = f"{n}x{n}"
    seed = episode["meta"].get("seed")

    # Size the offscreen buffer before the model compiles -- it is validated at compile
    # time, so a later request for a bigger frame cannot grow it retroactively. Monotonic
    # and idempotent, and doing it here (rather than only in run()) keeps the ASGI app
    # correct when it is served standalone or driven by TestClient, where Hydra never runs.
    ensure_offscreen_framebuffer(int(CFG["max_px"]))

    if seed is not None:
        env = MazeEnv(size=size, seed=int(seed), render=SERVER_RENDER)
        obs = env.reset()
        if np.array_equal(np.asarray(obs["maze_layout"], dtype=np.uint8), layout):
            return env, "seed"

        log.warning("seed %s no longer reproduces %s; replaying the stored layout",
                    seed, episode["key"])

    # Calibration builds throwaway envs, so it has to happen outside the patch context --
    # inside, those envs would inherit the fixed layout and the fit would be wrong.
    _pose_calibration(size)
    with use_fixed_layout(entity_layer_from_maze_layout(layout)):
        env = MazeEnv(size=size, seed=int(seed or 0), render=SERVER_RENDER)
        obs = env.reset()  # exactly once: the arena regenerates on every reset

    if not np.array_equal(np.asarray(obs["maze_layout"], dtype=np.uint8), layout):
        raise HTTPException(status_code=500, detail="could not rebuild the episode's maze")

    return env, "fixed_layout"


def _renderer_for(episode: dict):
    """The cached env/renderer for ``episode``, rebuilding only when it changes.

    Note the fixed-layout env must never be ``reset()`` again -- the patch is lifted on
    context exit, so a later reset would regenerate a random maze. Nothing here resets;
    the agent is moved with ``set_agent_pose``, which is a physics-only reset.
    """
    key = (episode["key"], int(CFG["max_px"]))
    if _ENV["key"] != key:
        env, source = _build_env(episode)
        n = int(episode["maze_layout"].shape[0])
        _ENV.update(key=key, env=env, renderer=orbit.OrbitRenderer(env._composer().physics),
                    n=n, source=source)
        log.info("built env for %s (%dx%d, via %s)", episode["key"], n, n, source)

    return _ENV["env"], _ENV["renderer"], _ENV["n"]


def _encode(rgb: np.ndarray, fmt: str, quality: int) -> tuple[bytes, str]:
    """Encode a frame. JPEG for interaction, PNG for a figure.

    PNG at 1024px costs ~300 ms to encode against ~3 ms for JPEG, which is the difference
    between a smooth drag and a slideshow -- so the interactive path is never PNG.
    """
    buf = io.BytesIO()
    if fmt == "png":
        Image.fromarray(rgb).save(buf, format="PNG")
        return buf.getvalue(), "image/png"

    Image.fromarray(rgb).save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue(), "image/jpeg"


def _scene(episode: dict, n: int, frame, show_path: bool, show_agent: bool, path_stride: int,
           cameras, show_line: bool = False):
    """The decorative-geom callback for the requested overlays, or None for a bare maze."""
    pos, dirs = episode["agent_pos"], episode["agent_dir"]
    last = len(pos) - 1

    def glyph(f, rgba):
        i = int(np.clip(f, 0, last))
        return orbit.camera_glyph(pos[i], dirs[i], n, rgba)

    parts = []
    budget = int(CFG["path_budget"])
    # One call per leg over its own slice, so the forward and return walks read as two
    # trajectories rather than one. The budget is per leg; a two-leg episode therefore
    # gets twice the markers, which is still far inside the scene's free geom slots.
    for span in episode["legs"]:
        rgba = orbit.leg_color(span["name"])
        seg = pos[span["start"]:span["stop"]]
        if len(seg) < 2:
            continue

        if show_line:
            # Before the beads, so that with both on the beads sit on top of the line.
            parts.append(orbit.path_line(seg, n, rgba=rgba, max_segments=budget))
        if show_path:
            parts.append(orbit.path_overlay(seg, n, rgba=rgba, stride=path_stride,
                                            max_markers=budget))
    # Pinned cameras take their colour from their position in the list, so a chip in the
    # sidebar and its frustum in the scene always agree.
    parts += [glyph(f, orbit.camera_color(k)) for k, f in enumerate(cameras)]
    # The live frame is drawn last and in white, so it stays readable on top of a pinned
    # camera parked at the same spot.
    if show_agent and frame is not None:
        parts.append(glyph(frame, orbit.CURRENT_CAMERA_COLOR))

    return orbit.combine(*parts) if parts else None


def _render(req, fmt: str) -> tuple[bytes, str, float]:
    """Shared body of /api/render and /api/save_png."""
    episode = _EPISODES.get(req.token)
    if episode is None:
        raise HTTPException(status_code=404, detail="unknown token (select an episode again)")

    px = int(req.px)
    if px < 1 or px > int(CFG["max_px"]):
        raise HTTPException(
            status_code=422,
            detail=f"px must be in 1..{CFG['max_px']} (the offscreen buffer this server was "
                   f"started with); raise max_px to render larger",
        )

    env, renderer, n = _renderer_for(episode)
    if req.frame is not None:
        i = int(np.clip(req.frame, 0, len(episode["agent_pos"]) - 1))
        d = episode["agent_dir"][i]
        env.set_agent_pose(*episode["agent_pos"][i], float(np.arctan2(d[1], d[0])))

    pose = orbit.OrbitPose(
        lookat=tuple(req.view.lookat), distance=req.view.distance,
        azimuth=req.view.azimuth, elevation=req.view.elevation, fovy=req.view.fovy,
    )
    # Model state, so it is set on every render rather than only when it changes.
    renderer.set_walker_visible(bool(req.show_walker))
    rgb = renderer.render(pose, px, px, scene_callback=_scene(
        episode, n, req.frame, req.show_path, req.show_agent,
        max(1, int(req.path_stride)), list(req.cameras), req.show_line))

    quality = int(getattr(req, "quality", 95))
    data, media = _encode(rgb, fmt, quality)
    return data, media, px


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    """Serve the single-page viewer."""
    return (_STATIC / "orbit.html").read_text()


@app.get("/api/config")
async def api_config() -> dict:
    """Server defaults, so the frontend can prefill its controls."""
    return {
        "dataset": str(CFG["dataset"]),
        "view_px": int(CFG["view_px"]),
        "figure_px": int(CFG["figure_px"]),
        "max_px": int(CFG["max_px"]),
        "jpeg_quality": int(CFG["jpeg_quality"]),
        "out_dir": str(CFG["out_dir"]),
        # So a sidebar chip can be painted the same colour as its frustum.
        "camera_colors": [orbit.color_hex(c) for c in orbit.CAMERA_COLORS],
        "current_camera_color": orbit.color_hex(orbit.CURRENT_CAMERA_COLOR),
        "leg_colors": {k: orbit.color_hex(v) for k, v in orbit.LEG_COLORS.items()},
    }


@app.post("/api/dataset")
async def api_dataset(req: DatasetRequest) -> dict:
    """Switch to another shard directory and list what is in it.

    Episode keys are shard-relative, so two datasets can carry the same key -- and the
    env cache is keyed on it. Both caches are therefore dropped on a switch rather than
    risking one dataset's maze being served for another's episode.
    """
    path = Path(req.dataset).expanduser()
    if not path.exists():
        raise HTTPException(status_code=422, detail=f"no such path: {path}")

    if not shard_paths(path):
        raise HTTPException(status_code=422, detail=f"no .tar shards under {path}")

    CFG["dataset"] = str(path)
    _EPISODES.clear()
    _ENV.update(key=None, env=None, renderer=None, n=None)
    episodes = _episode_list()
    log.info("dataset -> %s (%d episodes)", path, len(episodes))
    return {"dataset": str(path), "episodes": episodes, "n": len(episodes)}


@app.get("/api/episodes")
async def api_episodes() -> dict:
    """List the dataset's episodes (poses only; the frames are never read)."""
    episodes = _episode_list()
    return {"episodes": episodes, "n": len(episodes), "limit": int(CFG["list_limit"])}


@app.post("/api/episode")
async def api_episode(req: EpisodeRequest) -> dict:
    """Select an episode: build its env and return everything the viewer needs."""
    episode = _load_episode(int(req.index))
    _, renderer, n = _renderer_for(episode)

    # Warm the GL context and the view camera here rather than on the user's first
    # drag: creating them costs seconds, while every render afterwards is ~10 ms.
    # Clamped: a config with view_px above max_px would otherwise fail here with
    # dm_control's framebuffer error rather than anything about the setting.
    px = min(int(CFG["view_px"]), int(CFG["max_px"]))
    renderer.render(orbit.default_pose(n), px, px)

    token = f"{episode['key']}#{req.index}"
    _EPISODES[token] = episode
    pose = orbit.default_pose(n)
    return {
        "token": token,
        "key": episode["key"],
        "index": int(req.index),
        "size": n,
        "seed": episode["meta"].get("seed"),
        "source": _ENV.get("source"),
        "n_frames": int(len(episode["agent_pos"])),
        "legs": episode["legs"],
        "layout": episode["maze_layout"].tolist(),
        "view": pose._asdict(),
    }


@app.post("/api/view/random")
async def api_random_view(req: EpisodeRequest) -> dict:
    """A fresh random elevated viewpoint for the maze currently loaded."""
    n = _ENV["n"]
    if n is None:
        raise HTTPException(status_code=409, detail="select an episode first")

    return {"view": orbit.random_pose(n, np.random.default_rng())._asdict()}


@app.post("/api/view/frame")
async def api_frame_pose(req: FrameViewRequest) -> dict:
    """The free-camera pose that reproduces the agent's own view at ``frame``.

    Lets the main view be moved onto the agent's eye, so it shows what the frame-view
    panel shows -- same position, same downward tilt, and the egocentric camera's wider
    80 degree field of view rather than the free camera's default 45.
    """
    episode = _EPISODES.get(req.token)
    if episode is None:
        raise HTTPException(status_code=404, detail="unknown token (select an episode again)")

    _, _, n = _renderer_for(episode)
    i = int(np.clip(req.frame, 0, len(episode["agent_pos"]) - 1))
    pose = orbit.agent_camera_pose(episode["agent_pos"][i], episode["agent_dir"][i], n)
    return {"view": {**pose._asdict(), "lookat": list(pose.lookat)}, "frame": i}


@app.post("/api/render")
async def api_render(req: RenderRequest) -> Response:
    """Render the current view as JPEG bytes.

    Raw bytes rather than a base64 data URL: base64 adds a third again to every frame of
    an interactive drag, which is the one thing on this path that scales with resolution.
    """
    data, media, px = _render(req, "jpeg")
    return Response(content=data, media_type=media, headers={"X-Render-Px": str(px)})


@app.post("/api/frame_view")
async def api_frame_view(req: FrameViewRequest) -> Response:
    """The agent's own egocentric view at ``frame``, as JPEG bytes.

    Re-rendered from the cached env rather than read back from the shard: the stored
    frames are the largest thing in a sample by two orders of magnitude, and the env is
    already built, so ``render_poses`` is both cheaper and free of the 64px ceiling the
    stored frames were written at.
    """
    episode = _EPISODES.get(req.token)
    if episode is None:
        raise HTTPException(status_code=404, detail="unknown token (select an episode again)")

    px = int(req.px)
    if px < 1 or px > int(CFG["max_px"]):
        raise HTTPException(status_code=422, detail=f"px must be in 1..{CFG['max_px']}")

    env, _, _ = _renderer_for(episode)
    i = int(np.clip(req.frame, 0, len(episode["agent_pos"]) - 1))
    rgb = env.render_poses(episode["agent_pos"][i:i + 1], episode["agent_dir"][i:i + 1],
                           height=px, width=px)[0]
    data, media = _encode(rgb, "jpeg", int(CFG["jpeg_quality"]))
    return Response(content=data, media_type=media, headers={"X-Frame": str(i)})


class SaveTopdownRequest(BaseModel):
    """Write the top-down figure for the selected episode."""

    token: str
    out_dir: str | None = None


class SaveTopdownPngRequest(BaseModel):
    """Write a browser-rasterised copy of it; ``png`` is a data URL or bare base64."""

    token: str
    png: str
    out_dir: str | None = None
    stem: str | None = None  # pair the raster with the SVG that was just written


def _unique(out_dir: Path, stem: str, suffix: str) -> Path:
    """``<stem>_NNN.<suffix>`` in ``out_dir``, at the first index not taken."""
    i = 0
    while (out_dir / f"{stem}_{i:03d}{suffix}").exists():
        i += 1

    return out_dir / f"{stem}_{i:03d}{suffix}"


@app.post("/api/save_topdown")
async def api_save_topdown(req: SaveTopdownRequest) -> dict:
    """Write the episode's top-down figure as SVG, the way ``mmz-render-svg`` writes it.

    SVG is primary (editable, see :mod:`visulization.topdown_svg`); the markup is also
    returned so the browser can rasterise a PNG beside it.

    Defaults mirror ``configs/render_maze_svg.yaml`` so the button and the CLI agree.
    """
    episode = _EPISODES.get(req.token)
    if episode is None:
        raise HTTPException(status_code=404, detail="unknown token (select an episode again)")

    svg = topdown_svg(episode["raw"], cell=24, legs=("fwd", "bwd"), border=True,
                      line_width=float(CFG["topdown_line_width"]), floor_opacity=0.5,
                      legend=True)

    out_dir = Path(req.out_dir if req.out_dir else CFG["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"topdown_{episode['key'].replace('/', '_')}"
    path = _unique(out_dir, stem, ".svg")
    path.write_text(svg)
    log.info("saved top-down figure -> %s (%d kB)", path, len(svg) // 1024)
    # The raster reuses this exact stem, so the pair sits together in the directory.
    return {"path": str(path), "svg": svg, "stem": path.stem}


@app.post("/api/save_topdown_png")
async def api_save_topdown_png(req: SaveTopdownPngRequest) -> dict:
    """Write the browser-rasterised copy of the top-down figure."""
    episode = _EPISODES.get(req.token)
    if episode is None:
        raise HTTPException(status_code=404, detail="unknown token (select an episode again)")

    out_dir = Path(req.out_dir if req.out_dir else CFG["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    # Accept either a full data URL ("data:image/png;base64,...") or bare base64.
    raw = base64.b64decode(req.png.split(",", 1)[-1])

    if req.stem:
        path = out_dir / f"{req.stem}.png"
    else:
        path = _unique(out_dir, f"topdown_{episode['key'].replace('/', '_')}", ".png")

    path.write_bytes(raw)
    log.info("saved top-down raster -> %s (%d kB)", path, len(raw) // 1024)
    return {"path": str(path), "bytes": len(raw)}


# Where an export of the pinned camera views lands, under the run's out_dir.
_POV_SUBDIR = "pov_renders"


class SaveCamerasRequest(BaseModel):
    """Render every pinned camera's own view and write one bordered SVG each."""

    token: str
    cameras: list[int] = []      # frames pinned as cameras, in the order they were pinned
    px: int = 512                # rendered side of each view
    border: float = 24.0         # frame thickness, in the SVG's own px units
    out_dir: str | None = None


def _camera_svg(png: bytes, px: int, border: float, color: str, order: int,
                frame: int, leg: str) -> str:
    """One camera view as an SVG: the render, framed in that camera's colour.

    The frame is a real stroked ``<rect>``, not a drawn-on margin, so its width is one
    number to change in a vector editor. It sits fully outside the image by default --
    the canvas carries a ``border``-wide margin and the rect's stroke straddles the
    boundary between margin and image -- so nothing of the view is covered until the
    width is increased past the default.

    The render is embedded as a data URI rather than linked, so the file survives being
    moved or handed to someone else.
    """
    b = float(border)
    side = px + 2 * b
    uri = "data:image/png;base64," + base64.b64encode(png).decode()
    title = f"camera {order} - frame {frame} ({leg})"
    return "\n".join([
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{side:g}" height="{side:g}" viewBox="0 0 {side:g} {side:g}">',
        f"<title>{html.escape(title)}</title>",
        f'<desc>{html.escape(f"colour {color}, rendered at {px}px")}</desc>',
        f'<image id="camera-{order:02d}-view" x="{b:g}" y="{b:g}" '
        f'width="{px}" height="{px}" image-rendering="pixelated" xlink:href="{uri}"/>',
        # Centred on the image edge: with stroke-width == border the stroke exactly
        # fills the margin. Widening it in the editor grows it symmetrically from there.
        f'<rect id="camera-{order:02d}-border" x="{b / 2:g}" y="{b / 2:g}" '
        f'width="{px + b:g}" height="{px + b:g}" fill="none" '
        f'stroke="{color}" stroke-width="{b:g}"/>',
        "</svg>",
        "",
    ])


@app.post("/api/save_cameras")
async def api_save_cameras(req: SaveCamerasRequest) -> dict:
    """Render each pinned camera's own view and write it as a bordered SVG.

    The views are re-rendered from the cached env rather than read back from the shard,
    so they are not capped at the 64 px the dataset was built at -- the same reason the
    frame-view panel re-renders. Each lands as its own SVG, framed in the colour that
    camera has in the 3D scene, alongside one ``cameras.json`` recording the order,
    frame index, leg and colour of every view so a figure caption can be built from it.
    """
    episode = _EPISODES.get(req.token)
    if episode is None:
        raise HTTPException(status_code=404, detail="unknown token (select an episode again)")

    if not req.cameras:
        raise HTTPException(status_code=422, detail="no cameras pinned")

    px = int(req.px)
    if px < 1 or px > int(CFG["max_px"]):
        raise HTTPException(status_code=422, detail=f"px must be in 1..{CFG['max_px']}")

    env, _, _ = _renderer_for(episode)
    # Their own subfolder: one export is 2 files per camera plus an index, which would
    # otherwise bury the single top-down and orbit figures written beside them.
    out_dir = Path(req.out_dir if req.out_dir else CFG["out_dir"]) / _POV_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = episode["key"].replace("/", "_")
    last = len(episode["agent_pos"]) - 1

    def leg_of(i):
        return next((s["name"] for s in episode["legs"] if s["start"] <= i < s["stop"]), "")

    entries = []
    for order, raw_frame in enumerate(req.cameras, start=1):
        i = int(np.clip(raw_frame, 0, last))
        color = orbit.color_hex(orbit.camera_color(order - 1))
        rgb = env.render_poses(episode["agent_pos"][i:i + 1], episode["agent_dir"][i:i + 1],
                               height=px, width=px)[0]
        png, _ = _encode(rgb, "png", 100)

        name = f"{stem}_cam{order:02d}_frame{i:04d}"
        (out_dir / f"{name}.png").write_bytes(png)
        (out_dir / f"{name}.svg").write_text(
            _camera_svg(png, px, req.border, color, order, i, leg_of(i)))
        entries.append({
            "order": order,
            "frame": i,
            "leg": leg_of(i),
            "color": color,
            "rgba": [round(float(v), 4) for v in orbit.camera_color(order - 1)],
            "svg": f"{name}.svg",
            "png": f"{name}.png",
            "agent_pos": [round(float(v), 4) for v in episode["agent_pos"][i]],
            "agent_dir": [round(float(v), 4) for v in episode["agent_dir"][i]],
        })

    manifest = {
        "dataset": str(CFG["dataset"]),
        "episode": episode["key"],
        "seed": episode["meta"].get("seed"),
        "n_frames": int(len(episode["agent_pos"])),
        "px": px,
        "border": float(req.border),
        "cameras": entries,
    }
    index = out_dir / f"{stem}_cameras.json"
    index.write_text(json.dumps(manifest, indent=2))
    log.info("wrote %d camera view(s) of %s -> %s", len(entries), episode["key"], out_dir)
    return {"dir": str(out_dir), "index": str(index), "n": len(entries), "cameras": entries}


@app.post("/api/save_png")
async def api_save_png(req: SaveRequest) -> dict:
    """Render at full resolution and write a PNG next to the run."""
    data, _, px = _render(req, "png")
    out_dir = Path(req.out_dir if req.out_dir else CFG["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = _EPISODES[req.token]["key"].replace("/", "_")
    i = 0
    while (out_dir / f"orbit_{stem}_{i:03d}.png").exists():
        i += 1

    path = out_dir / f"orbit_{stem}_{i:03d}.png"
    path.write_bytes(data)
    log.info("saved %dx%d figure -> %s (%d kB)", px, px, path, len(data) // 1024)
    return {"path": str(path), "px": px, "bytes": len(data)}


@hydra.main(version_base=None, config_path=_CONF, config_name="orbit_ui")
def run(cfg: DictConfig) -> None:
    """Launch the orbit viewer (the ``mmz-orbit-ui`` console script)."""
    import uvicorn

    OmegaConf.resolve(cfg)

    global SERVER_RENDER
    CFG.update(
        dataset=str(cfg.dataset),
        out_dir=str(cfg.out_dir),
        view_px=int(cfg.view_px),
        figure_px=int(cfg.figure_px),
        max_px=int(cfg.max_px),
        jpeg_quality=int(cfg.jpeg_quality),
        path_budget=int(cfg.path_budget),
        list_limit=int(cfg.list_limit),
        topdown_line_width=float(cfg.topdown_line_width),
    )
    SERVER_RENDER = merge(RenderConfig, cfg.render)
    _log_access(str(cfg.host), int(cfg.port), "Memory Maze Orbit Viewer")
    uvicorn.run(app, host=str(cfg.host), port=int(cfg.port), log_level="info")


if __name__ == "__main__":
    run()
