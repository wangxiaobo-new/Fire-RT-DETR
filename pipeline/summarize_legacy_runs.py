#!/usr/bin/env python3
"""Import existing ``outputs/*/log.txt`` runs into ``experiments/legacy_runs.csv``.

This gives a searchable, version-controlled overview of experiments that were
run before the git/pipeline structure existed. Metrics logged under
``test_coco_eval_bbox`` came from ``val_dataloader`` (see det_solver.py).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from config_utils import (  # noqa: E402
    REGISTRY_COLUMNS,
    REPO_ROOT,
    load_config,
    normalize_output_dir,
    read_registry_rows,
    summarize_log,
    write_registry_rows,
)

OUTPUTS_DIR = REPO_ROOT / 'outputs'
CONFIGS_DIR = REPO_ROOT / 'DEIM-main' / 'configs'
LEGACY_PATH = REPO_ROOT / 'experiments' / 'legacy_runs.csv'


def scan_config_output_dirs() -> dict[str, list[str]]:
    mapping: dict[str, list[str]] = {}
    for cfg_path in sorted(CONFIGS_DIR.rglob('*.yml')) + sorted(CONFIGS_DIR.rglob('*.yaml')):
        try:
            cfg = load_config(cfg_path)
        except Exception:
            continue
        out = normalize_output_dir(cfg.get('output_dir'))
        if not out:
            continue
        mapping.setdefault(out, []).append(str(cfg_path.relative_to(REPO_ROOT)))
    return mapping


def main() -> None:
    cfg_map = scan_config_output_dirs()
    rows_by_id = read_registry_rows(LEGACY_PATH)

    for log_path in sorted(OUTPUTS_DIR.glob('*/log.txt')):
        run_dir = log_path.parent
        run_id = run_dir.name
        summary = summarize_log(log_path)
        if not summary:
            continue
        output_rel = str(run_dir.relative_to(REPO_ROOT))
        matched = cfg_map.get(output_rel, [])
        mtime = datetime.fromtimestamp(log_path.stat().st_mtime).isoformat(timespec='seconds')
        rows_by_id[run_id] = {
            'run_id': run_id,
            'status': 'legacy',
            'created_at': mtime,
            'updated_at': datetime.now().isoformat(timespec='seconds'),
            'git_commit': '',
            'config': '; '.join(matched),
            'overrides': '',
            'seed': '',
            'output_dir': output_rel,
            'epochs_completed': summary.get('epochs_completed', ''),
            'best_epoch': summary.get('best_epoch', ''),
            'best_val_AP': summary.get('best_val_AP', ''),
            'best_val_AP50': summary.get('best_val_AP50', ''),
            'best_val_AP75': summary.get('best_val_AP75', ''),
            'best_val_AR100': summary.get('best_val_AR100', ''),
            'n_parameters': summary.get('n_parameters', ''),
            'mean_epoch_time_sec': summary.get('mean_epoch_time_sec', ''),
            'notes': 'imported from outputs/*/log.txt; metrics = val_dataloader (logged as test_coco_eval_bbox)',
        }

    write_registry_rows(LEGACY_PATH, rows_by_id)
    print(f'Wrote {LEGACY_PATH.relative_to(REPO_ROOT)} with {len(rows_by_id)} legacy runs')
    for run_id in sorted(rows_by_id):
        r = rows_by_id[run_id]
        ap = r.get('best_val_AP')
        ap_s = f'{float(ap):.4f}' if isinstance(ap, (int, float)) or (isinstance(ap, str) and ap) else 'n/a'
        print(f"  {run_id:58s} best_ep={str(r.get('best_epoch')):>4s} AP={ap_s} cfg={r.get('config') or '-'}")


if __name__ == '__main__':
    main()
