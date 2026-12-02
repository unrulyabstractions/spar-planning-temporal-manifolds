#!/usr/bin/env bash
# Run box_steer_more.sh once box_steer_overnight.sh's driver has ended: wait for its wrapper's "driver ended" line, end
# that tmux session (its wrapper is only sleeping until its self-stop), then run the extension under a new wrapper.
# Kill the session by name only: `pkill -f <script>` also matches the tmux server's argv and kills every session.
# Usage (in tmux, bash -l): box_after_steer.sh <instance id> <gpu deadline unix> <hard stop unix>
set -uo pipefail
INSTANCE=${1:?instance id}; DEADLINE=${2:?gpu deadline}; HARD_STOP=${3:?hard stop}
cd "$(dirname "$0")"
until grep -q "job: driver ended" /workspace/results/steer/log.txt 2>/dev/null; do sleep 60; done
tmux kill-session -t steer 2>/dev/null
exec bash box_genpatch_job.sh "$INSTANCE" "$DEADLINE" "$HARD_STOP" 20 box_steer_more.sh /workspace/results/steer/log_more.txt
