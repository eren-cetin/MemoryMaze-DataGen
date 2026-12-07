"""The Memory Maze egocentric camera, in one place.

Every one of these constants is read off the dm_control walker model that memory_maze
instantiates -- ``dm_control/locomotion/walkers/assets/jumping_ball/jumping_ball_with_head.xml``::

    <body pos="0 0 0.6" quat="1 0 0 -1" name="head_body">
      <body name="egocentric_camera" pos="0 0.15 0.9" zaxis="0 -0.99503719021 0.09950371902">
        <joint name="camera_height" .../>  <joint name="camera_tilt" .../>
        <camera name="egocentric" fovy="80"/>

plus two overrides applied by the env: ``memory_maze/tasks.py`` passes ``camera_height=0.3``,
which rewrites **only** ``pos[2]`` (``jumping_ball.py``), and ``camera_control=False``
(the default) makes dm_control **remove** the ``camera_height`` / ``camera_tilt`` joints
-- so the mount is rigidly fixed for every frame of every episode.

Import camera constants from here rather than re-deriving them.

All lengths are in maze cells (``xy_scale = 2.0`` world units per cell) to match ``agent_pos``.
"""

from __future__ import annotations

# Vertical field of view, the MuJoCo camera's ``fovy``.
FOV_VERTICAL_DEG = 80.0

# Camera height above the floor: head_body 0.6 + local pos[2] 0.3 = 0.9 world / 2.0.
EYE_HEIGHT_CELLS = 0.45

# Wall top above the floor: z_height 1.5 world / 2.0 (MazeWithTargetsArena).
WALL_HEIGHT_CELLS = 0.75

# Fixed downward mount tilt: the camera body's zaxis is (0, -0.995, 0.0995), so the optical axis
# sits atan(0.0995 / 0.995) = atan(0.1) = 5.71 deg below horizontal.
# See `locomotion/walkers/jumping_ball.py`
CAMERA_PITCH_DEG = 5.71

# Fixed forward mount offset: pos[1] = 0.15 world / 2.0 = 0.075 cells. ``camera_height=0.3``
# overwrites only pos[2], so this survives -- and ``agent_pos`` reports the walker root body
# (memory_maze/wrappers.py), not the camera, so the camera sits this far ahead of agent_pos
# along the heading. The offset lives in the un-pitched head-body frame, i.e. it is horizontal.
CAMERA_FORWARD_OFFSET_CELLS = 0.075

# Default used for the released data (raycast without the offset); 0.075 matches MuJoCo's
# own depth buffer.
DATASET_FORWARD_OFFSET_CELLS = 0.0
