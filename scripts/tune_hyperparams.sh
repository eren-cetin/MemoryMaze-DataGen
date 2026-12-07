#!/usr/bin/env bash
# Sweep corner-curve hyperparameters and render one comparable video per config.
#
# The same seed is rolled out for every config (Hydra overrides), so the videos
# differ only by the (advance_radius, turn_thresh) choice.
#   advance_radius: how far before a corner the agent switches to the next
#                   waypoint. Larger = it starts turning earlier = gentler curves.
#   turn_thresh:    heading error (rad) above which it pivots in place. Higher is
#                   more curved, but too high (>~1.4) risks driving into walls.
#
# Usage: ./scripts/tune_hyperparams.sh [seed]
set -eu
cd "$(dirname "$0")/.."

SEED="${1:-1000}"
ADVANCE_RADII=(0.45 0.65 0.85)
TURN_THRESHS=(0.8 1.0 1.2)

echo "Sweeping seed=$SEED -> tuning/"
for ar in "${ADVANCE_RADII[@]}"; do
  for tt in "${TURN_THRESHS[@]}"; do
    out="tuning/tune_seed${SEED}_adv${ar}_turn${tt}.mp4"
    uv run mmz-render-tuning \
      seed="$SEED" trajectory.advance_radius="$ar" trajectory.turn_thresh="$tt" \
      out="$out" 2>/dev/null
  done
done
echo "done -> tuning/"
