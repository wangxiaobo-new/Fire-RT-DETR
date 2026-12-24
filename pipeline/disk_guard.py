#!/usr/bin/env python3
"""Disk-space safeguard for paper_v2 training runs.

Context
-------
Each 512x512 DEIM run writes ~0.7 GB checkpoints: periodic ``checkpoint*.pth``
(saved every 15 epochs until epoch 130), plus ``last.pth``, ``best_stg1.pth`` and
``best_stg2.pth``.  Over 23 queued runs that would accumulate ~200 GB without
pruning.  Only the val-selected checkpoints (``best_stg1.pth`` / ``best_stg2.pth``)
are needed after a run finishes, together with ``log.txt`` / ``result.json`` /
``eval_*.json``.

This script:
  * watches ``experiments/runs/*/result.json``;
  * for every completed paper_v2 run (status == "done", output under
    ``outputs/paper_v2/``), removes ``checkpoint*.pth`` and ``last.pth`` while
    keeping ``best_stg1.pth`` / ``best_stg2.pth`` and all logs/metrics;
  * never touches the legacy ``outputs/<old_run>`` directories;
  * logs freed bytes to ``outputs/disk_cleanup.log``;
  * reports free disk space and raises a flag if below the safety threshold.

Usage:
  python3 pipeline/disk_guard.py --once
  python3 pipeline/disk_guard.py --interval 60   # long-running watcher (tmux)
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "experiments" / "runs"
OUTPUTS_PAPER_V2 = REPO_ROOT / "outputs" / "paper_v2"
CLEANUP_LOG = REPO_ROOT / "outputs" / "disk_cleanup.log"
LOW_FLAG = REPO_ROOT / "outputs" / "disk_low.flag"


def free_gb() -> float:
    usage = shutil.disk_usage(str(REPO_ROOT))
    return usage.free / (1024 ** 3)


def log(msg: str) -> None:
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    CLEANUP_LOG.parent.mkdir(parents=True, exist_ok=True)
    with CLEANUP_LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def prune_output_dir(out_dir: Path, dry_run: bool = False) -> tuple[int, list[str]]:
    """Delete periodic/last checkpoints in a finished paper_v2 run.

    Only paths inside ``outputs/paper_v2/`` are eligible; legacy outputs are
    never touched.
    """
    try:
        out_dir.resolve().relative_to(OUTPUTS_PAPER_V2.resolve())
    except ValueError:
        return 0, []
    if not out_dir.exists():
        return 0, []
    freed = 0
    removed = []
    targets = list(out_dir.glob("checkpoint*.pth"))
    last = out_dir / "last.pth"
    if last.exists():
        targets.append(last)
    for p in sorted(targets):
        try:
            size = p.stat().st_size
            if not dry_run:
                p.unlink()
            freed += size
            removed.append(p.name)
        except OSError as e:
            log(f"WARN failed to remove {p}: {e}")
    return freed, removed


def scan_and_prune(dry_run: bool = False, min_free_warn_gb: float = 30.0) -> None:
    if not RUNS_DIR.exists():
        return
    pruned_any = False
    for result_path in sorted(RUNS_DIR.glob("*/result.json")):
        run_id = result_path.parent.name
        if not run_id.startswith("v2_"):
            continue
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if result.get("status") != "done":
            continue
        meta_path = result_path.parent / "meta.json"
        out_dir = None
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                rel = meta.get("output_dir")
                if rel:
                    out_dir = (REPO_ROOT / rel).resolve()
            except Exception:
                out_dir = None
        if out_dir is None:
            # fallback: canonical output path
            out_dir = (OUTPUTS_PAPER_V2 / run_id).resolve()
        freed, removed = prune_output_dir(out_dir, dry_run=dry_run)
        if removed:
            pruned_any = True
            log(f"{'[dry-run] ' if dry_run else ''}pruned {run_id}: "
                f"removed {len(removed)} files ({freed / 1e9:.2f} GB): {removed}")
    fg = free_gb()
    if fg < min_free_warn_gb:
        LOW_FLAG.parent.mkdir(parents=True, exist_ok=True)
        LOW_FLAG.write_text(f"free_gb={fg:.1f} threshold={min_free_warn_gb}\n", encoding="utf-8")
        log(f"WARNING: free disk space {fg:.1f} GB < threshold {min_free_warn_gb:.1f} GB")
    elif LOW_FLAG.exists():
        LOW_FLAG.unlink()
    if pruned_any or dry_run:
        log(f"disk free now: {fg:.1f} GB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--min-free-gb", type=float, default=30.0)
    args = ap.parse_args()

    if args.once:
        scan_and_prune(dry_run=args.dry_run, min_free_warn_gb=args.min_free_gb)
        return
    log(f"disk_guard started: interval={args.interval}s, min_free_gb={args.min_free_gb}, free={free_gb():.1f} GB")
    while True:
        try:
            scan_and_prune(dry_run=args.dry_run, min_free_warn_gb=args.min_free_gb)
        except Exception as e:
            log(f"ERROR in scan: {e}")
        time.sleep(max(5, args.interval))


if __name__ == "__main__":
    main()
