#!/usr/bin/env bash
# Wait until the main paper_v2_queue finishes (and no training process is left),
# then run the AttnRes DHF pilot queue serially on the single GPU.
# Started in tmux session `attnres_pilot_queue`.
set -euo pipefail
cd /home/wxb/mamba-main

while tmux has-session -t paper_v2_queue 2>/dev/null; do
  sleep 60
done
while pgrep -f "^python3 -u pipeline/run_queue.py --queue experiments/queue.yaml$" >/dev/null 2>&1; do
  sleep 60
done
while pgrep -f "python3 DEIM-main/train.py -c DEIM-main/configs/paper_v2/" >/dev/null 2>&1; do
  sleep 60
done

echo "[$(date '+%F %T')] main queue finished; starting AttnRes DHF pilot queue" >> outputs/pilot_queue_run.log
exec python3 -u pipeline/run_queue.py --queue experiments/queue_pilot_attnres.yaml >> outputs/pilot_queue_run.log 2>&1
