"""Environment adapter for the Memory Maze dm_env.

``_bootstrap`` is imported first and for its side effects: it sets MUJOCO_GL and
works around memory_maze's legacy-gym registration before dm_control loads, so
importing any submodule below gets that ordering for free.
"""

from . import _bootstrap  # noqa: F401  (side effects; must precede the rest)
from .builder import builder_for
from .maze_env import MazeEnv

__all__ = ["MazeEnv", "builder_for"]
