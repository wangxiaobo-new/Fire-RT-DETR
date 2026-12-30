#!/usr/bin/env bash
set -euo pipefail
cd /home/wxb/mamba-main
while tmux has-session -t attnres_center_seeds_queue 2>/dev/null; do sleep 60; done
while pgrep -f "^python3 -u pipeline/run_queue.py --queue experiments/queue_attnres_center_seeds.yaml$" >/dev/null 2>&1; do sleep 60; done
while pgrep -f "python3 DEIM-main/train.py" >/dev/null 2>&1; do sleep 60; done
echo "[$(date '+%F %T')] center seeds queue finished; starting next DHF queue" >> outputs/attnres_next_run.log
exec python3 -u pipeline/run_queue.py --queue experiments/queue_attnres_next.yaml >> outputs/attnres_next_run.log 2>&1
