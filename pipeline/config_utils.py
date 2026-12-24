"""Shared helpers for the experiment pipeline (config resolution + logging)."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
INCLUDE_KEY = '__include__'

REGISTRY_COLUMNS = [
    'run_id',
    'status',
    'created_at',
    'updated_at',
    'git_commit',
    'config',
    'overrides',
    'seed',
    'output_dir',
    'epochs_completed',
    'best_epoch',
    'best_val_AP',
    'best_val_AP50',
    'best_val_AP75',
    'best_val_AR100',
    'n_parameters',
    'mean_epoch_time_sec',
    'notes',
]


def _deep_merge(dst: Dict[str, Any], src: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in src.items():
        if k in dst and isinstance(dst[k], dict) and isinstance(v, dict):
            _deep_merge(dst[k], v)
        else:
            dst[k] = copy.deepcopy(v)
    return dst


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load a DEIM YAML config resolving ``__include__`` relative to the file."""
    p = Path(path)
    if not p.is_absolute():
        p = (REPO_ROOT / p).resolve()
    if not p.exists():
        raise FileNotFoundError(f'config not found: {p}')
    with p.open('r', encoding='utf-8') as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f'config root must be a mapping: {p}')

    merged: Dict[str, Any] = {}
    includes = raw.get(INCLUDE_KEY)
    if includes:
        if isinstance(includes, str):
            includes = [includes]
        for inc in includes:
            inc_path = Path(inc)
            if not inc_path.is_absolute():
                inc_path = (p.parent / inc_path).resolve()
            _deep_merge(merged, load_config(inc_path))
    _deep_merge(merged, {k: v for k, v in raw.items() if k != INCLUDE_KEY})
    return merged


def dictify(key_path: str, value: Any) -> Dict[str, Any]:
    if '.' not in key_path:
        return {key_path: value}
    head, rest = key_path.split('.', 1)
    return {head: dictify(rest, value)}


def parse_overrides(overrides: Optional[List[str]]) -> Dict[str, Any]:
    """Same semantics as ``train.py -u a.b=value``."""
    out: Dict[str, Any] = {}
    for item in overrides or []:
        if '=' not in item:
            raise ValueError(f'override must be key=value, got: {item!r}')
        key, raw_value = item.split('=', 1)
        value = yaml.load(raw_value, Loader=yaml.Loader)
        _deep_merge(out, dictify(key.strip(), value))
    return out


def resolve_effective_config(
    config_path: str | Path,
    overrides: Optional[List[str]] = None,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    cfg = load_config(config_path)
    _deep_merge(cfg, parse_overrides(overrides))
    if output_dir is not None:
        cfg['output_dir'] = output_dir
    return cfg


def normalize_output_dir(value: Any) -> Optional[str]:
    """Normalise ``./outputs/foo`` / absolute paths to a repo-relative posix path."""
    if not value:
        return None
    p = Path(str(value))
    if p.is_absolute():
        try:
            p = p.resolve().relative_to(REPO_ROOT)
        except ValueError:
            return str(p)
    parts = [part for part in p.as_posix().split('/') if part not in ('', '.')]
    return '/'.join(parts)


def summarize_log(log_path: str | Path) -> Dict[str, Any]:
    """Parse a DEIM ``log.txt`` (JSON-lines) into a compact summary.

    Note: the solver logs validation metrics under the key
    ``test_coco_eval_bbox`` even though it evaluates ``val_dataloader``.
    We keep the original name in ``raw_metric_key`` and label them ``best_val_*``.
    """
    log_path = Path(log_path)
    records: List[Dict[str, Any]] = []
    with log_path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line.startswith('{'):
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if not records:
        return {}

    def metric_key(r: Dict[str, Any]) -> float:
        m = r.get('test_coco_eval_bbox')
        if isinstance(m, (list, tuple)) and m:
            return float(m[0])
        return -math.inf

    best = max(records, key=metric_key)
    best_metrics = best.get('test_coco_eval_bbox') or []
    last = records[-1]
    times = [r.get('train_epoch_total_time_sec') for r in records
             if isinstance(r.get('train_epoch_total_time_sec'), (int, float))]

    def at(seq, idx):
        return float(seq[idx]) if isinstance(seq, (list, tuple)) and len(seq) > idx else None

    return {
        'epochs_completed': len(records),
        'last_epoch': last.get('epoch'),
        'best_epoch': best.get('epoch'),
        'best_val_AP': at(best_metrics, 0),
        'best_val_AP50': at(best_metrics, 1),
        'best_val_AP75': at(best_metrics, 2),
        'best_val_AR1': at(best_metrics, 6),
        'best_val_AR10': at(best_metrics, 7),
        'best_val_AR100': at(best_metrics, 8),
        'best_metrics_list': [float(x) for x in best_metrics] if best_metrics else [],
        'last_val_AP': at(last.get('test_coco_eval_bbox') or [], 0),
        'n_parameters': best.get('n_parameters', last.get('n_parameters')),
        'mean_epoch_time_sec': (sum(times) / len(times)) if times else None,
        'raw_metric_key': 'test_coco_eval_bbox',
    }


def write_registry_rows(registry_path: Path, rows_by_id: Dict[str, Dict[str, Any]]) -> None:
    import csv

    registry_path.parent.mkdir(parents=True, exist_ok=True)
    with registry_path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=REGISTRY_COLUMNS)
        writer.writeheader()
        for run_id in sorted(rows_by_id):
            row = rows_by_id[run_id]
            writer.writerow({c: row.get(c, '') for c in REGISTRY_COLUMNS})


def read_registry_rows(registry_path: Path) -> Dict[str, Dict[str, Any]]:
    import csv

    rows: Dict[str, Dict[str, Any]] = {}
    if not registry_path.exists():
        return rows
    with registry_path.open('r', encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            run_id = row.get('run_id') or ''
            if run_id:
                rows[run_id] = dict(row)
    return rows
