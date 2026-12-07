"""The Memory Maze ``.npz`` schema and the ``dataset.json`` sidecar writer.

A ``maze_zip`` dataset is a single ``episodes.zip`` of one ``.npz`` per episode
(keyed ``%06d``), the original Memory Maze release layout (read side:
data/dataset.py). The ``dataset.json`` sidecar writer is shared by the dataset
builders and the UI's Save button.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

# npz keys for the maze_zip format (mirrors the original Memory Maze .npz layout,
# with depth added). MazeVideoDataset reads image/agent_pos/agent_dir; the rest
# are ignored by it but available to other consumers.
MAZE_NPZ_SCHEMA = {
    "image": "(T,64,64,3) uint8 egocentric RGB",
    "agent_pos": "(T,2) float32 agent (x,y) in cells",
    "agent_dir": "(T,2) float32 heading vector",
    "maze_layout": "(T,15,15) uint8 1=floor 0=wall (constant over T)",
    "depth": "(T,64,64) float16 metric z-depth in cells (inf=sky); omitted if include_depth=false",
    "n_forward|n_turn|n_return": "int scalars: forward | rotation | reverse frame counts",
}


def write_sidecar(remote, remote_dir, local_dir, sidecar: dict):
    """Write ``dataset.json`` next to the shards/zip (remote or local)."""
    data = json.dumps(sidecar, indent=2).encode()
    if remote:
        subprocess.run(
            ["ssh", remote, f"cat > {remote_dir}/dataset.json"], input=data, check=True
        )
    else:
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / "dataset.json").write_bytes(data)
