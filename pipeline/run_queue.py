#!/usr/bin/env python3
"""Unattended experiment queue runner for the flame-detection paper.

Design goals
------------
* Never edit a previous config in place: each run points at a versioned YAML
  config file; the queue only specifies config path + optional CLI overrides.
* Every run gets a traceable snapshot under ``experiments/runs/<run_id>/``:
  ``meta.json`` (command, git commit, timestamps, status),
  ``config.resolved.yml`` (effective config after includes/overrides) and
  ``result.json`` (parsed metrics after completion).
* One CSV registry ``experiments/registry.csv`` indexes all runs.
* Completed runs are skipped automatically, so the queue can be re-run safely
  (e.g. from cron / tmux) until all experiments are done.

Queue YAML example::

    defaults:
      config: DEIM-main/configs/deim_rtdetrv2/deim_r50vd_coordatt_exitfuse_stage4_MAL.yml
      seed: 0

    runs:
      - id: v2_base_seed0
        config: DEIM-main/configs/paper_v2/v2_base.yml
        overrides: ["epoches=150"]
        output_dir: outputs/paper_v2/v2_base_seed0
        notes: "baseline on cleaned split"
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import yaml

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from config_utils import (  # noqa: E402
    REPO_ROOT,
    normalize_output_dir,
    read_registry_rows,
    resolve_effective_config,
    summarize_log,
    write_registry_rows,
)

TRAIN_SCRIPT = REPO_ROOT / 'DEIM-main' / 'train.py'
EXPERIMENTS_DIR = REPO_ROOT / 'experiments'
REGISTRY_PATH = EXPERIMENTS_DIR / 'registry.csv'
RUNS_DIR = EXPERIMENTS_DIR / 'runs'
PAPER_V2_OUTPUTS = REPO_ROOT / 'outputs' / 'paper_v2'


def free_disk_gb() -> float:
    return shutil.disk_usage(str(REPO_ROOT)).free / (1024 ** 3)


def prune_intermediate_checkpoints(output_dir: Path) -> None:
    """After a paper_v2 run completes, keep only best_stg1/best_stg2 checkpoints.

    Deletes periodic ``checkpoint*.pth`` and ``last.pth`` inside
    ``outputs/paper_v2/`` only; legacy outputs are never touched.
    """
    try:
        output_dir.resolve().relative_to(PAPER_V2_OUTPUTS.resolve())
    except ValueError:
        return
    removed = []
    freed = 0
    targets = list(output_dir.glob('checkpoint*.pth'))
    last = output_dir / 'last.pth'
    if last.exists():
        targets.append(last)
    for f in sorted(targets):
        try:
            freed += f.stat().st_size
            f.unlink()
            removed.append(f.name)
        except OSError as e:
            print(f'[prune] WARN failed to remove {f}: {e}', flush=True)
    if removed:
        print(f'[prune] {output_dir.name}: removed {len(removed)} intermediate checkpoints '
              f'({freed / 1e9:.2f} GB freed)', flush=True)


def now_iso() -> str:
    return datetime.now().isoformat(timespec='seconds')


def git_info() -> Dict[str, Any]:
    def run(cmd: List[str]) -> str:
        try:
            return subprocess.check_output(cmd, cwd=str(REPO_ROOT), text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return ''

    commit = run(['git', 'rev-parse', 'HEAD'])
    dirty = run(['git', 'status', '--porcelain', '--untracked-files=no'])
    return {'commit': commit, 'dirty': bool(dirty)}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Run queued training experiments with snapshots and registry updates.')
    p.add_argument('--queue', default=str(EXPERIMENTS_DIR / 'queue.yaml'), help='Queue YAML path (default: experiments/queue.yaml)')
    p.add_argument('--only', nargs='*', default=None, help='Only run these run ids')
    p.add_argument('--dry-run', action='store_true', help='Print resolved commands without running training')
    p.add_argument('--force', action='store_true', help='Re-run even if a completed result exists / output dir has log.txt')
    p.add_argument('--no-prune', action='store_true', help='Keep periodic checkpoint*.pth and last.pth after a run finishes')
    p.add_argument('--python', default=None, help='Python executable for train.py (default: current interpreter)')
    args = p.parse_args()
    if not Path(args.queue).exists() and args.queue == str(EXPERIMENTS_DIR / 'queue.yaml'):
        p.error('no experiments/queue.yaml found; copy experiments/queue.example.yaml and edit it')
    return args


def run_one(run_cfg: Dict[str, Any], args: argparse.Namespace, registry_rows: Dict[str, Dict[str, Any]]) -> None:
    run_id = str(run_cfg['id'])
    config_path = run_cfg['config']
    overrides = [str(x) for x in (run_cfg.get('overrides') or [])]
    seed = run_cfg.get('seed')
    cfg = resolve_effective_config(config_path, overrides, output_dir=run_cfg.get('output_dir'))
    output_dir = normalize_output_dir(run_cfg.get('output_dir') or cfg.get('output_dir'))
    if not output_dir:
        raise ValueError(f'[{run_id}] cannot determine output_dir from queue or config')

    run_dir = RUNS_DIR / run_id
    result_path = run_dir / 'result.json'
    output_abs = REPO_ROOT / output_dir
    log_path = output_abs / 'log.txt'

    if not args.force:
        if result_path.exists():
            try:
                res = json.loads(result_path.read_text(encoding='utf-8'))
                if res.get('status') == 'done':
                    print(f'[skip] {run_id}: already done (result at {result_path.relative_to(REPO_ROOT)})')
                    return
            except Exception:
                pass
        if log_path.exists():
            print(f'[abort] {run_id}: {log_path.relative_to(REPO_ROOT)} already exists but no done result; '
                  f'use a new output_dir or --force')
            return

    python_exe = args.python or sys.executable
    cmd = [python_exe, str(TRAIN_SCRIPT.relative_to(REPO_ROOT)), '-c', config_path]
    if overrides:
        cmd += ['-u', *overrides]
    cmd += ['--output-dir', output_dir]
    if seed is not None:
        cmd += ['--seed', str(seed)]

    if args.dry_run:
        print(f'[dry-run] {run_id}: cd {REPO_ROOT} && {shlex.join(cmd)}')
        return

    min_free_gb = float(os.environ.get('PAPER_V2_MIN_FREE_GB', '20'))
    fg = free_disk_gb()
    if fg < min_free_gb:
        raise SystemExit(f'[disk] abort {run_id}: free disk {fg:.1f} GB < safety threshold {min_free_gb:.1f} GB; '
                         f'free space or prune outputs/paper_v2 before continuing')

    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / 'config.resolved.yml').open('w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    g = git_info()
    meta = {
        'run_id': run_id,
        'status': 'running',
        'started_at': now_iso(),
        'finished_at': None,
        'git_commit': g['commit'],
        'git_dirty': g['dirty'],
        'config': config_path,
        'overrides': overrides,
        'seed': seed,
        'output_dir': output_dir,
        'command': cmd,
        'notes': run_cfg.get('notes', ''),
    }
    (run_dir / 'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')

    row = registry_rows.get(run_id, {'run_id': run_id, 'created_at': now_iso()})
    row.update({
        'status': 'running',
        'updated_at': now_iso(),
        'git_commit': g['commit'],
        'config': config_path,
        'overrides': '; '.join(overrides),
        'seed': '' if seed is None else seed,
        'output_dir': output_dir,
        'notes': run_cfg.get('notes', ''),
    })
    registry_rows[run_id] = row
    write_registry_rows(REGISTRY_PATH, registry_rows)

    output_abs.mkdir(parents=True, exist_ok=True)
    train_log = run_dir / 'train.log'
    print(f'[run] {run_id}: {shlex.join(cmd)}', flush=True)
    status = 'failed'
    with train_log.open('w', encoding='utf-8') as lf:
        proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
        rc = proc.wait()
    if rc == 0:
        status = 'done'

    summary = summarize_log(log_path) if log_path.exists() else {}
    result = {'run_id': run_id, 'status': status, 'return_code': rc, 'finished_at': now_iso(), **summary}
    (run_dir / 'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    meta['status'] = status
    meta['finished_at'] = result['finished_at']
    meta['return_code'] = rc
    (run_dir / 'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')

    row.update({
        'status': status,
        'updated_at': result['finished_at'],
        'epochs_completed': summary.get('epochs_completed', ''),
        'best_epoch': summary.get('best_epoch', ''),
        'best_val_AP': summary.get('best_val_AP', ''),
        'best_val_AP50': summary.get('best_val_AP50', ''),
        'best_val_AP75': summary.get('best_val_AP75', ''),
        'best_val_AR100': summary.get('best_val_AR100', ''),
        'n_parameters': summary.get('n_parameters', ''),
        'mean_epoch_time_sec': summary.get('mean_epoch_time_sec', ''),
    })
    registry_rows[run_id] = row
    write_registry_rows(REGISTRY_PATH, registry_rows)
    if status == 'done' and not args.no_prune:
        prune_intermediate_checkpoints(output_abs)
    print(f'[{status}] {run_id}: result -> {result_path.relative_to(REPO_ROOT)}')


def pull_review_feedback_before_experiment() -> None:
    """Pull GitHub review feedback before launching any (non dry-run) experiment."""
    script = REPO_ROOT / 'pipeline' / 'pre_experiment_pull.sh'
    if not script.exists():
        return
    try:
        subprocess.run(['bash', str(script)], timeout=45, check=False)
    except Exception as exc:  # never block training if review sync is unavailable
        print(f'[warn] pre-experiment review pull failed: {exc}')


def main() -> None:
    args = parse_args()
    if not args.dry_run:
        pull_review_feedback_before_experiment()
    queue_path = Path(args.queue)
    if not queue_path.is_absolute():
        queue_path = (REPO_ROOT / queue_path).resolve()
    with queue_path.open('r', encoding='utf-8') as f:
        queue = yaml.safe_load(f) or {}

    defaults = queue.get('defaults') or {}
    runs = queue.get('runs') or []
    selected = set(args.only) if args.only else None
    seen_ids = set()
    registry_rows = read_registry_rows(REGISTRY_PATH)

    for item in runs:
        merged = {**defaults, **(item or {})}
        if 'id' not in merged or 'config' not in merged:
            raise ValueError(f'queue run must define id and config: {item}')
        run_id = str(merged['id'])
        if run_id in seen_ids:
            raise ValueError(f'duplicate run id in queue: {run_id}')
        seen_ids.add(run_id)
        if selected is not None and run_id not in selected:
            continue
        run_one(merged, args, registry_rows)


if __name__ == '__main__':
    main()
