"""MuJoCo/dm_control import bootstrap -- must run before any dm_control use.

Sets the MuJoCo render backend and works around memory_maze's legacy-``gym``
registration *before* importing dm_control. ``env/__init__.py`` imports this
module first, so importing any ``memorymaze_datagen.env`` submodule is enough to
get the ordering right; nothing else in the package needs to care.

Re-exports the dm_control and memory_maze handles the rest of ``env`` builds on.
"""

import logging
import os
import sys

# MuJoCo render backend. memory_maze defaults to 'egl' (Linux/GPU); on macOS
# neither egl nor osmesa is available, so use glfw. Set before importing
# memory_maze so its default does not take effect. Override via the env var.
# glfw needs an X display, so on a headless Linux node it fails at the first
# render with "an OpenGL platform library has not been loaded".
os.environ.setdefault("MUJOCO_GL", "glfw" if sys.platform == "darwin" else "egl")

# Importing memory_maze fully runs its __init__, which tries to register legacy
# gym envs and re-raises ImportError when gym is missing. The submodule
# ``memory_maze.tasks`` is fully imported before that raise, so we recover it
# from sys.modules.
logging.getLogger("absl").setLevel(logging.ERROR)  # silence dm_control chatter
try:
    import memory_maze  # noqa: F401  (registers + raises if legacy gym absent)
except ImportError:
    pass

# Re-exported for the rest of the package: importing them here rather than in
# each consumer is what guarantees they land after the MUJOCO_GL setup above.
from dm_control.locomotion.arenas import covering as _covering  # noqa: F401
from dm_control.locomotion.arenas import labmaze_textures as _labmaze_textures  # noqa: F401
from dm_control.locomotion.arenas import mazes as _mazes  # noqa: F401
from dm_control.locomotion.props import target_sphere as _target_sphere  # noqa: F401
from dm_control.mujoco import engine as mujoco_engine  # noqa: F401  (render.orbit)

tasks = sys.modules["memory_maze.tasks"]
maze_mod = sys.modules["memory_maze.maze"]
