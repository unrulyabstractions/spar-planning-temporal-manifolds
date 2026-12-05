#!/usr/bin/env bash
# Stop a Plato box run: the tmux session, the self-stop wrapper, the driver and its downloads/extractions. Run as a
# script so that `pkill -f` cannot match the ssh command that started it.
tmux kill-session -t "${1:?tmux session}" 2>/dev/null
pkill -f box_genpatch_job.sh; pkill -f box_driver2.sh; pkill -f snapshot_download; pkill -f "plato\.(extract|steer|analyze)"
sleep 3
echo "left: $(pgrep -fc 'box_genpatch_job|box_driver2|snapshot_download|plato\.(extract|steer|analyze)')"
