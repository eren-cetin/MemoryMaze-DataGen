"""Browser UI for hand-authoring Memory Maze trajectory samples.

A small FastAPI server (:mod:`memorymaze_datagen.ui.app`) pairs a canvas
frontend with the env + rollout stack: the user generates a random maze, draws a
path on the layout, and the server rolls out the walk, previews the journey
video, and appends the episode to a WebDataset shard (legs layout). Launched with
``uv run mmz-ui``.
"""
