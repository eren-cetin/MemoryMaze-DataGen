"""Memory Maze there-and-back trajectory dataset generation.

Submodules are imported explicitly (e.g. ``from memorymaze_datagen.data.dataset
import MazeVideoDataset``) so that using the lightweight loader does not pull
in the heavy MuJoCo / dm_control stack that trajectory generation needs.
"""

__version__ = "0.1.0"
