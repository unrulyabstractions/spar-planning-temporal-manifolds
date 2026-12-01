#!/usr/bin/env bash
# Run box_layer_climb.sh once genpatch2's driver has ended: wait for the wrapper's "driver ended" line, end that
# wrapper (it is only sleeping until its self-stop), then run the climb under a new wrapper with the same hard stop.
# Usage (in tmux, bash -l): box_after_genpatch.sh <instance id> <climb gpu deadline unix> <hard stop unix>
set -uo pipefail
INSTANCE=${1:?instance id}; DEADLINE=${2:?gpu deadline}; HARD_STOP=${3:?hard stop}
cd "$(dirname "$0")"
until grep -q "job: driver ended" /workspace/results/genpatch2/log.txt 2>/dev/null; do sleep 60; done
# Kill only that session (SIGHUP ends its wrapper). Never `pkill -f box_genpatch_job.sh`: the tmux server's argv keeps
# the first session's command, so the pattern matches the server and kills every session, this one included.
tmux kill-session -t genpatch2 2>/dev/null
exec bash box_genpatch_job.sh "$INSTANCE" "$DEADLINE" "$HARD_STOP" 30 box_layer_climb.sh /workspace/results/hillclimb/log.txt
