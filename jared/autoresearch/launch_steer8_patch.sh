#!/usr/bin/env bash
# Starts E25 in tmux under the on-box deadline: GPU work until now + GPU_MIN, the box stops itself by now + STOP_MIN
# (or 15 min after the driver ends, whichever is first).
# Usage on the box: launch_steer8_patch.sh <vast instance id> [GPU_MIN 165] [STOP_MIN 195]
set -euo pipefail
INSTANCE=${1:?instance id}; GPU_MIN=${2:-165}; STOP_MIN=${3:-195}
cd "$(dirname "$0")"
now=$(date +%s)
tmux new -d -s e25 "bash -l -c 'bash $PWD/box_genpatch_job.sh $INSTANCE $((now + GPU_MIN * 60)) $((now + STOP_MIN * 60)) 15 box_steer8_patch.sh /workspace/results/steer8_patch/log.txt'"
sleep 2
tmux ls
cat /workspace/results/steer8_patch/log.txt
