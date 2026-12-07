"""PyTorch dataset for the Memory Maze ``maze_zip`` datasets (see data/maze_zip.py).

``MazeVideoDataset`` reads the ``episodes.zip`` archives the ``maze_zip`` builder
writes -- one ``.npz`` per episode with ``image`` ``(T,64,64,3)`` uint8 plus
first-person pose (``agent_pos``, ``agent_dir``). N episodes are cached in RAM at
startup and served as deterministic fixed-length snippets (start seeded by
``base_seed + idx``). Each item exposes the snippet's frames plus an
``(intrinsics, extrinsics)`` camera pair built from the agent pose, so it drops
straight into a camera-conditioned video trainer.

Per item:
  - ``image``:      float ``[-1, 1]``, ``(T, 3, H, W)``
  - ``scene_id``:   always 0 (maze has no natural scene id)
  - ``intrinsics``: ``(T, 3, 3)`` normalized FoV-only K
  - ``extrinsics``: ``(T, 4, 4)`` c2w from ``agent_pos`` + ``agent_dir``,
                    frame-0-normalized so ``c2w[0] = I``
  - ``scene``:      ``"<split>_NNNN"``

The builder stores ``depth`` and ``maze_layout`` in each ``.npz`` too; this
loader ignores them (it reads only ``image`` + pose).
"""

from __future__ import annotations

import io
import math
import zipfile
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import Dataset

from ..render.camera import CAMERA_PITCH_DEG, DATASET_FORWARD_OFFSET_CELLS


def _build_intrinsics(
    num_frames: int, height: int, width: int, fov_vertical_deg: float
) -> torch.Tensor:
    """(T, 3, 3) **normalized** intrinsics shared across frames (FoV-only).

    Returns ``fx/W, fy/H, cx/W, cy/H``, normalized by image size for a UV grid in
    [0, 1]; pixel-space intrinsics would collapse the rays.

    For square images: fx_norm = fy_norm = 0.5 / tan(fov_vert/2).
    For non-square: fx scales by W and fy by H independently.
    """
    fov_rad = math.radians(fov_vertical_deg)
    fy_pixel = (height / 2.0) / math.tan(fov_rad / 2.0)
    fx_pixel = fy_pixel  # square pixels: vertical FoV determines both
    K = torch.tensor(
        [
            [fx_pixel / width, 0.0, 0.5],
            [0.0, fy_pixel / height, 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    return K.unsqueeze(0).expand(num_frames, 3, 3).contiguous()


def _agent_pose_to_c2w(
    agent_pos: np.ndarray,
    agent_dir: np.ndarray,
    eye_height: float,
    pitch_deg: float = CAMERA_PITCH_DEG,
    forward_offset: float = DATASET_FORWARD_OFFSET_CELLS,
) -> torch.Tensor:
    """Build (T, 4, 4) c2w from Memory Maze agent state.

    ``agent_pos`` (T, 2) and unit ``agent_dir`` (T, 2) live in a z-up plane; they map
    to a y-up world as ``(x, y) -> (x, eye_height, -y)``, where the y flip preserves
    rotation handedness. The camera basis satisfies ``right x down = forward``:

      right_world   = forward x up        (col 0 of c2w; image right)
      down_world    = forward x right     (col 1 of c2w; image down)
      forward_world = (cos theta, 0, sin theta)  (col 2 of c2w; agent heading)

    Every frame is then premultiplied by ``inv(c2w[0])`` so that ``c2w[0] = I`` and
    later frames are relative to the snippet's starting pose.
    """
    T = agent_pos.shape[0]

    # The camera is mounted forward_offset cells ahead of the root body that agent_pos
    # reports, so offset in maze space first, then map. Normalize the heading first so the
    # offset is a true distance in cells.
    heading = np.asarray(agent_dir, dtype=np.float32)[:, :2]
    heading = heading / np.clip(np.linalg.norm(heading, axis=-1, keepdims=True), 1e-8, None)
    pos_cam = np.asarray(agent_pos, dtype=np.float32)[:, :2] + float(forward_offset) * heading

    # Maze (x, y) floor -> world (x, eye_height, -y). The y-axis flip is what
    # converts maze handedness to our y-up world handedness.
    eye = torch.zeros(T, 3, dtype=torch.float32)
    eye[:, 0] = torch.from_numpy(pos_cam[:, 0].copy()).float()
    eye[:, 1] = float(eye_height)
    eye[:, 2] = -torch.from_numpy(pos_cam[:, 1].copy()).float()

    forward = torch.zeros(T, 3, dtype=torch.float32)
    forward[:, 0] = torch.from_numpy(heading[:, 0].copy()).float()
    forward[:, 2] = -torch.from_numpy(heading[:, 1].copy()).float()
    forward = forward / forward.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    up = torch.tensor([0.0, 1.0, 0.0]).expand(T, 3)
    right = torch.cross(forward, up, dim=-1)
    right = right / right.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    down = torch.cross(forward, right, dim=-1)  # = -up for a level camera

    if pitch_deg:
        # Tilt the optical axis down about the camera's own right axis, matching the depth
        # raycaster's basis. right is the rotation axis, so the triad stays orthonormal and
        # right-handed (right x down = forward).
        cp = math.cos(math.radians(float(pitch_deg)))
        sp = math.sin(math.radians(float(pitch_deg)))
        forward, down = cp * forward + sp * down, -sp * forward + cp * down

    R_c2w = torch.stack([right, down, forward], dim=-1)  # (T, 3, 3)
    c2w = torch.zeros(T, 4, 4, dtype=torch.float32)
    c2w[:, :3, :3] = R_c2w
    c2w[:, :3, 3] = eye
    c2w[:, 3, 3] = 1.0

    # Normalize so frame 0 is identity. (1, 4, 4) @ (T, 4, 4) -> (T, 4, 4).
    c2w_inv_0 = torch.linalg.inv(c2w[0:1])
    c2w = c2w_inv_0 @ c2w
    return c2w


class MazeVideoDataset(Dataset):
    """In-RAM cache of N Memory Maze episodes, serving fixed snippets per index."""

    def __init__(
        self,
        cfg: DictConfig,
        split: str,
        num_samples: int,
        base_seed: int,
    ):
        self.split = split
        self.num_frames = int(cfg.num_frames)
        self.height = int(cfg.height)
        self.width = int(cfg.width)

        cam_cfg = cfg.camera
        self._eye_height = float(cam_cfg.eye_height)

        data_root = Path(cfg.data_root)
        if split == "train":
            zip_files = [data_root / z for z in cfg.train_zips]
        else:
            zip_files = [data_root / cfg.held_out_zip]

        # Enumerate all .npz members across the chosen zips.
        all_members: list[tuple[Path, str]] = []
        for zp in zip_files:
            with zipfile.ZipFile(zp) as zf:
                for name in zf.namelist():
                    if name.endswith(".npz"):
                        all_members.append((zp, name))

        all_members.sort()  # deterministic ordering before subsample
        if not all_members:
            raise RuntimeError(f"No .npz episodes found in {zip_files}")

        rng = np.random.default_rng(base_seed)
        n = min(num_samples, len(all_members))
        if num_samples > len(all_members):
            print(
                f"[MazeVideoDataset/{split}] requested {num_samples} episodes, "
                f"only {len(all_members)} available -- loading all of them."
            )

        idxs = rng.permutation(len(all_members))[:n]
        members = [all_members[i] for i in idxs]

        # Load image + pose into RAM. Pose is small (T_ep * 4 floats per
        # episode = ~32 KB); negligible vs. the ~12 MB image tensor.
        episodes: list[torch.Tensor] = []
        agent_positions: list[torch.Tensor] = []
        agent_dirs: list[torch.Tensor] = []
        snippet_starts: list[int] = []
        start_rng = np.random.default_rng(base_seed + 1)
        for zp, name in members:
            with zipfile.ZipFile(zp) as zf, zf.open(name) as f:
                raw = f.read()

            with np.load(io.BytesIO(raw)) as data:
                img = data["image"]  # (T_ep, H, W, 3) uint8
                pos = np.asarray(data["agent_pos"], dtype=np.float32)
                heading = np.asarray(data["agent_dir"], dtype=np.float32)

            assert img.shape[-3] == self.height and img.shape[-2] == self.width, (
                f"episode {name} is {img.shape[-3]}x{img.shape[-2]}, "
                f"config requires {self.height}x{self.width}"
            )
            assert pos.shape[0] == img.shape[0] and heading.shape[0] == img.shape[0], (
                f"episode {name} pose length ({pos.shape[0]}) != image frame count ({img.shape[0]})"
            )

            episodes.append(torch.from_numpy(img.copy()))
            agent_positions.append(torch.from_numpy(pos.copy()))
            agent_dirs.append(torch.from_numpy(heading.copy()))
            T_ep = img.shape[0]
            max_start = max(T_ep - self.num_frames, 0)
            snippet_starts.append(int(start_rng.integers(0, max_start + 1)) if max_start > 0 else 0)

        self._episodes = episodes
        self._agent_pos = agent_positions
        self._agent_dir = agent_dirs
        self._snippet_starts = snippet_starts

        # Intrinsics depend only on FoV + resolution -- shared across all snippets.
        self._intrinsics_template = _build_intrinsics(
            self.num_frames, self.height, self.width, float(cam_cfg.fov_vertical_deg)
        )

    def __len__(self) -> int:
        return len(self._episodes)

    def __getitem__(self, idx: int) -> dict:
        episode = self._episodes[idx]  # (T_ep, H, W, 3) uint8
        start = self._snippet_starts[idx]
        end = start + self.num_frames
        clip = episode[start:end]  # (T, H, W, 3) uint8
        # uint8 [0, 255] -> float [-1, 1] in (T, 3, H, W) layout.
        clip_f = clip.permute(0, 3, 1, 2).contiguous().float().div_(255.0).mul_(2.0).sub_(1.0)
        # Per-snippet pose -> c2w. Cheap (T*~50 ops); done lazily so storage
        # stays as raw pose arrays rather than pre-built 4x4 matrices per snippet.
        c2w = _agent_pose_to_c2w(
            self._agent_pos[idx][start:end].numpy(),
            self._agent_dir[idx][start:end].numpy(),
            eye_height=self._eye_height,
        )
        return {
            "image": clip_f,
            "scene_id": 0,
            "intrinsics": self._intrinsics_template,
            "extrinsics": c2w,
            "scene": f"{self.split}_{idx:04d}",
        }


if __name__ == "__main__":
    import sys

    from omegaconf import OmegaConf

    # Smoke test: point at a maze_zip dataset dir (containing episodes.zip).
    root = sys.argv[1] if len(sys.argv) > 1 else "maze_out"
    cfg = OmegaConf.create(
        {
            "data_root": root,
            "train_zips": ["episodes.zip"],
            "held_out_zip": "episodes.zip",
            "height": 64,
            "width": 64,
            "num_frames": 16,
            "camera": {"eye_height": 0.45, "fov_vertical_deg": 80.0},
        }
    )
    ds = MazeVideoDataset(cfg, "train", num_samples=4, base_seed=0)
    print(f"episodes: {len(ds)}")
    item = ds[0]
    for k, v in item.items():
        print(f"  {k:11s} {tuple(v.shape) if torch.is_tensor(v) else v}")
