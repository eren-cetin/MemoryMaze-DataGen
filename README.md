# MemoryMaze-DataGen

Generate a **there-and-back trajectory dataset** in [Memory Maze](https://github.com/jurgisp/memory-maze), with aligned **egocentric RGB**, **ground-truth metric depth**, agent **pose**, and the **maze layout** -- written in [WebDataset](https://github.com/webdataset/webdataset) shard format and optionally streamed straight to a compute cluster.

Each episode drives an agent along a realistic route through the maze (the *forward* leg), then turns around and retraces the same path facing the opposite way (the *return* leg) -- a natural "there and back" journey rather than a backwards walk.

## What a trajectory looks like

The agent motion is designed to look natural rather than robotic:

- **Realistic route, not a random walk** -- a stochastic tour of the maze's goal cells via BFS shortest paths, with occasional wandering detours (no wall-banging).
- **Diagonal cuts across open space** -- line-of-sight "string-pulling" collapses the grid-aligned corridor path into straight diagonal shortcuts through rooms.
- **Turns while moving** -- the agent arcs through corners (forward + turn) instead of stopping to pivot; diagonal junctions are rounded so it flows through them.
- **Faithful reverse retrace** -- the return leg re-walks the recorded path backwards, ending within a fraction of a cell of the start; if frames are left, the walk continues onto a fresh route rather than idling.
- **Hidden goal objects** -- the target spheres are sunk below the floor so the corridors render clean (path planning still uses their positions), which also skips their per-step contact checks.
- **Optional target border** -- memory_maze paints the current target's colour as a 2px ring on every frame (its task signal). `render=noborder` (or `render.show_borders=false`) removes it for a clean egocentric view.

Ground-truth depth is raycast from the maze geometry per frame (no learned model) and is pixel-aligned with the RGB.

## Install

The project is a self-contained [uv](https://docs.astral.sh/uv/) environment; all
dependencies (and exact versions) live in `pyproject.toml` + `uv.lock`.

```bash
uv sync                 # create .venv from the lockfile
uv run mmz-preview      # run an entrypoint inside the env
```

Notes:
- `mujoco` is pinned to `3.8.1`: dm-control 1.0.41 references `MjModel.flex_bandwidth`, removed in mujoco 3.9.
- On macOS the render backend is GLFW (the scripts set `MUJOCO_GL=glfw` automatically). GLFW needs a display, so **on a headless Linux box or a cluster node set `MUJOCO_GL=egl`** -- otherwise the first render fails.
- `memory_maze` registers `gym` envs and raises on import when `gym` is absent; the scripts recover `memory_maze.tasks` and build the `dm_env` directly, so no `gym` is needed.

## SMART data

The Memory Maze data of SMART was built at this commit. Run on a Linux machine with a GPU
(`export MUJOCO_GL=egl`). `<smart>` below is the SMART checkout, which expects the clean
episodes in `data/maze/raw/{train,eval}` and the retrieval evaluation sets in
`data/maze/eval/<L>x64x64`.

**Training set.** The released Memory Maze 15x15 episodes, re-rendered at 64x64 without the
target border and without the target objects:

1. Download the Memory Maze 15x15 offline dataset (`eval.zip` and `train-part0.zip` ...
   `train-part9.zip`) from the [Memory Maze](https://github.com/jurgisp/memory-maze) project
   into `data/` of this repo. If Google Drive rate-limits the download, use a mirror listed
   by the Memory Maze project. Convert only after every train part has finished downloading.
2. Convert to WebDataset shards (writes `data/memory-maze-15x15/{train,eval}`, with
   raycast depth):

   ```bash
   DATA_DIR=data OUT_ROOT=data/memory-maze-15x15 ./scripts/convert_maze_zip.sh both
   ```

3. Re-render clean. Each episode gets its own wall palette (seed `1_000_000 + i`), and the
   run is resumable (`jobs`, `num_workers` / `worker_id` split it across processes and machines):

   ```bash
   uv run mmz-rerender render=noborder render.show_targets=false input_dir=data/memory-maze-15x15/train output_dir=<smart>/data/maze/raw/train
   uv run mmz-rerender render=noborder render.show_targets=false input_dir=data/memory-maze-15x15/eval output_dir=<smart>/data/maze/raw/eval
   ```

SMART's `scripts/data/encode_maze.sh` then cuts every episode into overlapping 401-frame
windows (stride 50) and encodes them.

**Retrieval evaluation sets.** There-and-back episodes with `L` forward frames, a 21-frame
turn and `L` return frames, in a 15x15 maze, borderless, targetless and with the `seen_mask`.
Episode `i` uses seed `1000 + i`, so all lengths share their mazes. SMART's released
evaluation sets are these; to rebuild one:

```bash
uv run mmz-build-retrieval trajectory=retrieval trajectory.size=15x15 trajectory.n_forward=401 trajectory.n_turn=21 trajectory.n_return=401 render=noborder render.show_targets=false render.visibility.enabled=true layout=legs compress=true base_seed=1000 n_samples=1000 samples_per_shard=16 local_dir=<smart>/data/maze/eval/401x64x64 jobs=4
```

| `L` | `n_samples` | `samples_per_shard` |
| --- | --- | --- |
| 201 | 250 | 25 |
| 401 | 1000 | 16 |
| 801 | 1000 | 8 |
| 1601 | 1000 | 4 |
| 3201 | 250 | 8 |

`samples_per_shard` only sets the shard layout (the episodes depend on the seed alone); the
values above give the released shard names.

## Usage

All commands run inside the env via `uv run`, and are configured with
[Hydra](https://hydra.cc/) (see [Configuration](#configuration) below). Each
entrypoint is a `mmz-*` console script (equivalently `python -m
memorymaze_datagen.cli.<name>`).

### Preview one episode

```bash
uv run mmz-preview
uv run mmz-preview seed=3 trajectory=retrieval
```

Writes `journey_rgb_depth_topdown.mp4` -- a side-by-side **RGB | depth | top-down** panel of one episode -- plus a machine-readable `journey_rgb_depth_topdown.json` (pose track + stuck report).

### Maze size

`memory_maze` ships presets for 9x9/11x11/13x13/15x15 only. Any other **odd,
square** size is built on demand at the 15x15 room density, so a bigger maze
looks like a 15x15 that simply carries on further:

```bash
uv run mmz-preview trajectory.size=41x41
uv run mmz-build-retrieval trajectory.size=81x81 n_samples=100
```

Odd is a hard requirement -- labmaze builds the outer grid as `n + 2` and rejects
even dimensions. A bad size fails immediately with the reason.

| size | rooms | targets | per-frame |
| --- | --- | --- | --- |
| `15x15` | 9 | 6 | ~5 ms |
| `31x31` | 38 | 12 | ~13 ms |
| `81x81` | 262 | 32 | ~80 ms |

Rooms hold the 15x15 density (9 per 225 cells), but **targets scale with the
side rather than the area**: they only serve as tour subgoals here, and each one
adds per-frame work.

Past `31x31` the arena shares one material per floor variation and wall face
(MuJoCo caps a model at 999 materials), so frames differ slightly from the stock
renderer; sizes up to `31x31` use the stock code.

Two things to size for: cost tracks maze **area** (the numbers above are per
`env.step` on an RTX 4090; a 3223-frame 41x41 episode takes ~2 min end to end),
and so does coverage -- a fixed `n_forward` walks the same distance whatever the
maze size, so raise the frame budget if you want comparable exploration.

### Build the dataset

```bash
# Local: writes train-*.tar shards + dataset.json into local_dir (outputs/data/retrieval)
uv run mmz-build-retrieval

# Pick a trajectory preset and size:
uv run mmz-build-retrieval trajectory=reasoning n_samples=100

# Parallel and resumable: rerun the same command to continue a killed run
uv run mmz-build-retrieval n_samples=5000 jobs=64

# Streamed to another machine over SSH (nothing large lands on the local disk):
uv run mmz-build-retrieval remote=<host> remote_dir=<remote dir>/memory-maze
```

The output is a WebDataset directory with a `dataset.json` sidecar. The `layout` key picks
the schema:

- `layout=legs` (default): `train-%06d.tar` shards, one sample per episode under a `%06d`
  key, with every per-frame array split into the `fwd` | `turn` | `bwd` legs.
- `layout=flat`: `shard-%06d.tar` shards under `r%06d` keys, each array stored once over the
  whole episode (the schema of the converted and re-rendered training set); the leg
  counts stay in the `json`.

Members of a `legs` sample (`flat` drops the `<leg>.` prefix):

| Member | Shape / dtype | Contents |
| --- | --- | --- |
| `<leg>.image.npy` | `(T_leg, 64, 64, 3)` uint8 | egocentric RGB |
| `<leg>.depth.npy` | `(T_leg, 64, 64)` float16 | metric z-depth in cells (`inf` = sky); `include_depth=false` omits it |
| `<leg>.seen_mask.npy` | `(T_leg, 64, 64)` uint8 | `0` unseen on the forward leg, `1` seen, `2` no geometry; only with `render.visibility.enabled=true` |
| `<leg>.agent_pos.npy` | `(T_leg, 2)` float32 | agent `(x, y)` in cell units |
| `<leg>.agent_dir.npy` | `(T_leg, 2)` float32 | heading vector |
| `maze_layout.npy` | `(N, N)` uint8 | `1` = floor, `0` = wall; `N` = the maze size |
| `cell_texture.npy` | `(N+2, N+2)` uint8 | per-cell texture index into `json.textures` (outer ring = border wall) |
| `json` | | seed, `n_forward`/`n_turn`/`n_return` frame counts, stuck summary, textures |

### Load in PyTorch

```python
from memorymaze_datagen.data.retrieval_webdataset import load_retrieval_webdataset

ds = load_retrieval_webdataset("<shard dir>/train-{000000..000009}.tar")
sample = next(iter(ds))   # {fwd, turn, bwd: {image, agent_pos, agent_dir, ...}, maze_layout, meta}
```

The pipeline splits shards across distributed nodes and DataLoader workers; wrap it in a
plain `torch.utils.data.DataLoader`.

### Verify pose/video alignment

Render `[RGB | plucker moment | plucker direction]` videos from converted shards (the
`shard-*.tar` layout written by `mmz-convert-zip` and the builders):

```bash
uv run mmz-verify-sample dataset_dir=/path/to/memory-maze-15x15/train num_samples=4
```

The camera comes from the `render` group (`render.camera.fov_vertical_deg=80`,
`render.camera.eye_height=0.45`) -- the true maze MuJoCo values, shared with the depth raycast.
If poses and video are aligned, the direction panel's hue field pans exactly with the camera's
turns while the moment panel evolves only under translation.

### Top-down SVG figures

Draw an episode's maze from its own stored textures, with the agent's path on top:

```bash
uv run mmz-render-svg dataset=<shard dir> n_samples=4
```

Reads the layout, `cell_texture` and pose from the shards (no env rollout) and writes an
editable `topdown_<key>.svg` per episode (one `<rect>` per cell) into
`outputs/render_maze_svg/<run>/`. The forward leg is solid black, the return dashed magenta.
Knobs: `cell_px=16`, `legs=[fwd,turn,bwd]` (`legs=[]` for the bare maze), `border=false`,
`line_width=0.18`, `floor_opacity=0.5`, `legend=false`.

`frame_stride=100` additionally writes the agent's own view at every 100th frame of each drawn
leg, and marks those spots on the map:

```bash
uv run mmz-render-svg dataset=<shard dir> frame_stride=100
```

PNGs land in `pov_<key>/<leg>_<ordinal>_frame<index>.png` (the 4th marker on the forward path
is `fwd_04_frame0300.png`), upscaled nearest-neighbour to `frame_px=256`.

### Look at an episode from above

```bash
uv run mmz-orbit-ui dataset=<shard dir>   # http://127.0.0.1:8001
```

A second browser UI that renders a built episode with MuJoCo from an **elevated free camera**
(`render/orbit.py`) instead of the agent's eye, so textures and lighting match the dataset
frames. It runs as its own process on port 8001, so it can run beside `mmz-ui`.

- **Controls:** drag to orbit, scroll to zoom, **W/A/S/D** pan the look-at point, **Q/E**
  lower and raise it, the **arrow keys** turn the camera in place. The frame slider scrubs
  the episode; the forward leg is drawn white, the return leg amber.
- **Random viewpoint** samples a fresh angle; **Save PNG** writes a lossless still into `out_dir`.
- **Save topdown figure** writes the `mmz-render-svg` map as SVG (plus a PNG rasterised by the browser).
- **Agent view at this frame** shows the agent's egocentric view; **Move view to this frame**
  puts the main camera on the agent's eye.
- **Pin camera at this frame** draws that frame's camera frustum in the scene; click a chip
  to jump back to it, `x` to unpin.
- **Show trajectory**, **Show trajectory line**, **Subsample** and **Show walker body**
  toggle the path overlays and the agent's body.
- The **dataset box** switches shard directory without restarting the server.

Config keys (`configs/orbit_ui.yaml`): `view_px` (interactive frames, JPEG), `figure_px`
(Save PNG), `max_px` (caps both; raise it for print figures), `path_budget`,
`topdown_line_width`.

### Author a sample in the browser

```bash
uv run mmz-ui          # serves http://127.0.0.1:8000
```

A local canvas UI for hand-drawing a trajectory instead of sampling one. Click
**New maze** to generate a random layout at the size in the box beside it
(15x15 by default; any odd size), then click the green spawn circle and **drag along the
corridors** to draw a walk (segments that would cross a wall are rejected). **Generate**
rolls the agent along the stroke and previews the **RGB | depth | top-down** journey video;
**Save** appends the episode to the dataset.

- The **mouse/hand toggle** switches between *draw* mode and *edit* mode (drag, box-select
  or insert points). **Coarsen** thins the control points, **Jiggle** applies a smooth
  in-corridor perturbation, and **Procedural** fills the active layer with a planned tour
  (`planning.tour`, as the dataset builder uses). **Save board PNG** writes the board image to
  `png_dir`.
- **+ trajectory** adds colour-coded layers on the same maze; **Generate all** rolls them all
  out and plays their videos in sync, with trim bars and **Match shortest length**. Save
  appends each layer as its own episode.
- **Start backward trajectory** draws the return leg, starting at the forward stroke's last
  point. Both legs are walked continuously in one episode, so `n_turn` is 0.
- The sliders expose the `advance_radius` / `turn_thresh` steering knobs; the **Target
  border** checkbox is the per-rollout form of `render.show_borders`.
- Large mazes still fit on screen but cells get small; **Procedural** is the easier way in.

Saves use the **legs** layout of `mmz-build-retrieval`: episodes under a bare `%06d` key in
`<out_dir>/train-{NNNNNN}.tar`, rolling to a new shard every `shard_size` (default 256)
episodes, with a `dataset.json` sidecar, so they read through `load_retrieval_webdataset`
like a generated set. A trajectory without a return leg saves with `n_return = 0`.
`seen_mask` is not computed.

The server is a Hydra app (`configs/ui.yaml`): override `host`, `port`, `size`,
`out_dir`, `shard_size`, `include_depth`, and anything in the `render` group
(`render.show_borders`, `render.resolution`):

```bash
uv run mmz-ui port=9000 shard_size=512 out_dir=/data/mm size=41x41
```

**Running it on a remote machine.** The server binds loopback, so if it runs on
a cluster node while your browser is local, tunnel in. Startup logs the exact
command with this host and port filled in, e.g.

```
Memory Maze Trajectory Studio -> http://127.0.0.1:8000
on node-01.example.org -- if your browser is elsewhere, open an SSH tunnel:
	ssh -N -L 8000:127.0.0.1:8000 <user>@node-01.example.org
	behind a login node, add:	-J <user>@<login-host>
	then browse to:	http://127.0.0.1:8000
```

Remember `MUJOCO_GL=egl` there -- the default GLFW backend needs a display.

### Tune the motion

```bash
./scripts/tune_hyperparams.sh [seed]      # sweep configs, one comparable video per config
uv run mmz-render-tuning seed=1000 trajectory.turn_thresh=0.8 out=tuning/t.mp4
```

Sweep with Hydra multirun, e.g. `mmz-render-tuning -m trajectory.turn_thresh=0.8,1.2,1.6`.

## Configuration

Every entrypoint is a Hydra app; configs live in `configs/`:

```
configs/
  trajectory/         # where the agent goes and how it drives
    base.yaml         # maze size, N/K/M frame budget, planner, motion shaping, diversity
    reasoning.yaml    # preset: longer, more exploratory (inherits base)
    retrieval.yaml    # preset: shorter, more direct (inherits base)
  render/             # how a frame is produced, from camera to MP4
    default.yaml      # resolution, show_borders, show_targets, camera, depth, video
    noborder.yaml     # preset: no target ring, and the outer depth left unmasked
    hires.yaml        # preset: 256px egocentric render
  nvs_method/         # NVS target sampling: hard.yaml | jiggle.yaml
  build_retrieval_dataset.yaml  # retrieval builder: n_samples, seeds, output
  build_nvs_dataset.yaml        # NVS pair builder
  convert_maze_zip.yaml         # released .npz-in-.zip -> WebDataset
  verify_sample.yaml            # pose/video alignment check
  preview.yaml        # single-episode render
  render_tuning.yaml  # one comparable tuning video
  render_maze_svg.yaml  # top-down SVG figures from built shards
  ui.yaml             # mmz-ui server: host/port, size, out_dir, shard_size, include_depth, png_dir
  orbit_ui.yaml       # mmz-orbit-ui server: dataset, port, view/figure/max px
```

Every entrypoint composes both groups, so the same knob means the same thing everywhere.

- **Swap a preset:** `trajectory=reasoning`, `render=noborder`.
- **Override any knob:** `trajectory.n_forward=200 trajectory.turn_thresh=0.8 render.resolution=128`.
- **Override entrypoint settings:** `n_samples=100 remote=<host>`.

The defaults live once, as dataclasses in `memorymaze_datagen/config.py`; the YAML
holds only what a run overrides. An undeclared key is a named error at startup
rather than a `TypeError` inside a worker.

Each run is self-contained under `outputs/<job>/` (`hydra.job.chdir=true`): the resolved config + overrides + log **and** the generated artifacts (videos, WebDataset shards, JSON logs) all land there. Override an output path to send it elsewhere (e.g. `out=/abs/path.mp4`), and `remote=<host>` still streams shards to the cluster. Input paths given relative (e.g. `dataset=outputs/build/webdataset`) are resolved against your launch directory.

## Key hyperparameters

Configured in `configs/trajectory/base.yaml` and passed to `rollout_episode(seed, traj, render)`.

| Key | Default | Effect |
| --- | --- | --- |
| `size` | `15x15` | inner maze size in cells; any odd square (see [Maze size](#maze-size)) |
| `n_forward` / `n_turn` / `n_return` | `101 / 21 / 101` | exact frame budget: forward N, rotation K, reverse M |
| `smooth_clearance` | `0.4` | line-of-sight wall margin for diagonal cuts; lower = more diagonal, `null` = off |
| `round_iters` | `2` | junction-rounding passes so diagonal turns flow |
| `advance_radius` | `0.5` | switch to the next waypoint this far out; small tracks the rounded curve closely |
| `turn_thresh` | `1.0` | heading error (rad) above which it pivots in place; U-shaped: lower pivots at corners, higher jams into walls |
| `tour_policy` | `targets` | what the tour aims at: `targets` (the goal spheres) or `coverage` (nearest cell not yet walked). `coverage` explores more; `trajectory=retrieval` uses it |
| `tour_temperature` | `3.0` | route-diversity: subgoal ordering randomness. Under `coverage`, ~0 is the tightest sweep (always the nearest unvisited cell) |
| `tour_detour_prob` | `0.35` | chance per step to pick a subgoal at random rather than by distance |
| `waypoint_jitter` | `0.3` | off-centre waypoint offset so paths don't hug wall-parallel lines |
| `max_stuck_retries` | `2` | extra re-rolls to route around a wall-jam |

Rendering is its own group, `configs/render/default.yaml`:

| Key | Default | Effect |
| --- | --- | --- |
| `resolution` | `64` | egocentric camera side in px; drives the RGB render and the depth raycast together |
| `show_borders` | `true` | draw memory_maze's target-colour ring on each RGB frame; `false` also unmasks the matching ring of depth |
| `show_targets` | `false` | render the goal spheres. They only drive the task reward, so they are buried by default, which also makes stepping much faster. Set per process, not per request |
| `camera.*` | see file | the MuJoCo camera (fov 80, eye 0.45, pitch 5.71); `forward_offset` is `0.0`, as in the released data (see `render/camera.py`) |
| `depth.exact` | `true` | exact grid traversal (`render/grid_dda.py`); `false` uses a fixed-step marcher |
| `depth.border_px` | `null` | width of the blanked depth ring; `null` derives it from the frame size |
| `depth.max_depth` / `depth.march_step` | `30.0` / `0.04` | raycast cutoff, and the step size used only when `exact: false` |
| `visibility.enabled` | `false` | compute and store the per-pixel "was this surface already seen on the forward leg?" mask, so the turn/reverse legs can be scored only where the agent has something to retrieve. Adds a `seen_mask` to the episode and to every leg of the retrieval shards. Nothing to tune: occlusion is decided by walking the maze between camera and surface |
| `video.fps` / `video.depth_vis_max` | `20` / `8.0` | MP4 frame rate and depth colorization far-clip |

## Layout

The `memorymaze_datagen/` package is grouped by function:

```
memorymaze_datagen/
  config.py                  dataclass schemas: the one definition of every knob
  env/       _bootstrap.py   MUJOCO_GL + legacy-gym import order (imported first)
             patches.py      target burial, offscreen framebuffer, shared arena materials
             builder.py      builder_for: maze-size string -> env builder, any odd square
             maze_env.py     MazeEnv: dm_env adapter with a reset/step dict API
             pose.py         auto-calibrated agent-pose -> qpos fit, cached per size
  planning/  grid.py         cell math, BFS trees/paths, coverage, route smoothing
             tour.py         subgoal tours: goal-seeking or maze-covering
             route.py        plan_route: the forward route shared by builders and UI
             spline_qp.py    corridor-constrained cubic B-spline planner
             jiggle.py       analytical trajectory jiggle for NVS targets
             nvs_target.py   per-frame hard-target sampling for NVS pairs
  control/   steering.py     heading math + discrete steering policy
             motion.py       paced spin, waypoint following, retrace-home
  rollout/   episode.py      rollout_episode: forward, stop+spin, reverse-to-start
             route.py        rollout_route: walk a hand-drawn waypoint path
             _common.py      shared params block, segment padding, depth raycast
             stuck.py        detect/classify where the agent stalls
             logging.py      machine-readable trajectory + stuck JSON log
  render/    camera.py       the egocentric camera model, derived from the walker xml
             rays.py         that camera in torch: poses -> origins, basis, pixel rays
             grid_dda.py     exact ray-vs-grid traversal, shared by depth and the mask
             depth.py        raycast ground-truth metric depth from layout + pose
             visibility.py   per-pixel "seen on the forward leg?" mask, by exact
                             reprojection + line-of-sight through the maze
             plucker.py      pose -> c2w/K -> per-pixel Plucker rays
             topdown.py      top-down map with the agent trail
             video.py        write MP4 + compose the RGB|depth|top-down triptych
  data/      dataset.py      MazeVideoDataset: camera-conditioned loader over episodes.zip
             maze_zip.py     .npz schema and dataset.json sidecar
             webdataset_io.py  sharded WebDataset writing, resumable and parallel
  visulization/
             episodes.py     read layout/texture/pose from shards, skipping the frames
             topdown_svg.py  editable per-cell SVG map, with the trajectory overlay
  cli/                       Hydra entrypoints (the mmz-* console scripts)
  ui/        app.py          FastAPI server for the draw-a-trajectory browser UI
             orbit_app.py    FastAPI server for the elevated-view episode inspector
             tunnel.py       the URL + SSH-tunnel banner both servers log at startup
             static/         the single-page frontends (mmz-ui, mmz-orbit-ui)
  tools/     lint.py         uv run lint (ruff check --fix + format)
```

## License

MIT, see `LICENSE`.
