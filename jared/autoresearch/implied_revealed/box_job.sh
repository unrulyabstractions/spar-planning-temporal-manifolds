#!/usr/bin/env bash
# Job wrapper for box_genpatch.sh with the budget enforced on the box (a session that watches it can sleep):
# GPU work under `timeout` until GPU_DEADLINE, then the box stops itself at the earlier of HARD_STOP and 30 min after
# the driver ends (time to `just sync` / `just down` from home). The watchdog's own idle limit (60 min) is too slow
# for the cap. It stops with vast.ai's per-instance key, as infra/services.sh does, and never prints it.
# Usage (in tmux, bash -l): box_genpatch_job.sh <instance id> <gpu deadline unix> <hard stop unix> [grace min, 30]
#   [driver, box_genpatch.sh] [log, /workspace/results/genpatch2/log.txt]
# A longer grace keeps the box up for follow-up jobs; HARD_STOP still caps the spend.
set -uo pipefail
INSTANCE=${1:?instance id}; GPU_DEADLINE=${2:?gpu deadline}; HARD_STOP=${3:?hard stop}; GRACE_MIN=${4:-30}
DRIVER=${5:-box_genpatch.sh}; LOG=${6:-/workspace/results/genpatch2/log.txt}
cd "$(dirname "$0")"
mkdir -p "$(dirname "$LOG")"
note() { echo "== $(date '+%H:%M:%S') job: $*" >> "$LOG"; }

note "GPU deadline $(date -d @"$GPU_DEADLINE" '+%H:%M'), hard stop $(date -d @"$HARD_STOP" '+%H:%M')"
timeout $(( GPU_DEADLINE - $(date +%s) )) bash "$DRIVER" "$GPU_DEADLINE" >> "$LOG" 2>&1
note "driver ended, exit $?"

stop_at=$(( $(date +%s) + GRACE_MIN * 60 )); [ "$stop_at" -gt "$HARD_STOP" ] && stop_at=$HARD_STOP
note "stopping the box at $(date -d @"$stop_at" '+%H:%M') unless it is taken down first"
sleep $(( stop_at > $(date +%s) ? stop_at - $(date +%s) : 0 ))

KEY=${CONTAINER_API_KEY:-}
[ -n "$KEY" ] || KEY=$(grep -s '^CONTAINER_API_KEY=' /etc/environment | tail -1 | cut -d= -f2- | tr -d '"')
[ -n "$KEY" ] || KEY=$(tr '\0' '\n' 2>/dev/null < /proc/1/environ | grep '^CONTAINER_API_KEY=' | cut -d= -f2-)
[ -n "$KEY" ] || { note "no CONTAINER_API_KEY: cannot self-stop (the watchdog stops it after its idle limit)"; exit 1; }
for attempt in 1 2 3 4 5; do
    note "self-stop, attempt $attempt"
    vastai stop instance "$INSTANCE" --api-key "$KEY" > /dev/null 2>&1 && { note "stop sent"; exit 0; }
    sleep 60
done
note "self-stop FAILED (the watchdog stops it after its idle limit)"
