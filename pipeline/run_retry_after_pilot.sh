#!/usr/bin/env bash
# Wait until the AttnRes pilot queue finishes, then run the r03 retry queue serially.
set -euo pipefail
cd /home/wxb/mamba-main
while tmux has-session -t attnres_pilot_queue 2>/dev/null; do sleep 60; done
while pgrep -f "^python3 -u pipeline/run_queue.py --queue experiments/queue_pilot_attnres.yaml$" >/dev/null 2>&1; do sleep 60; done
while pgrep -f "python3 DEIM-main/train.py -c DEIM-main/configs/paper_v2/" >/dev/null 2>&1; do sleep 60; done
echo "[$(date '+%F %T')] pilot queue finished; starting r03 retry queue" >> outputs/retry_queue_run.log
exec python3 -u pipeline/run_queue.py --queue experiments/queue_r03_retry.yaml >> outputs/retry_queue_run.log 2>&1
