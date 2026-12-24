#!/usr/bin/env python3
"""Summarize paper_v2 runs from experiments/registry.csv.

Usage:
    python3 pipeline/summarize_paper_v2.py
    python3 pipeline/summarize_paper_v2.py --out revision/results_summary.md
"""
from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / 'experiments' / 'registry.csv'
QUEUE = ROOT / 'experiments' / 'queue.yaml'
METRICS = ['best_val_AP', 'best_val_AP50', 'best_val_AP75', 'best_val_AR100']
HEADER = ['run_id', 'status', 'epochs_completed', 'best_epoch'] + METRICS + ['n_parameters', 'mean_epoch_time_sec']


def fmt(v, nd=4):
    if v in (None, ''):
        return '-'
    try:
        x = float(v)
        if math.isnan(x):
            return '-'
        return f'{x:.{nd}f}'
    except Exception:
        return str(v)


def group_name(run_id: str) -> str:
    # v2_base_seed0 -> v2_base ; v2_mal_g05_seed0 -> v2_mal_g05
    return re.sub(r'_seed\d+$', '', run_id)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None, help='write markdown summary to this path')
    ap.add_argument('--all', action='store_true', help='include non-v2 / legacy rows')
    args = ap.parse_args()

    rows = []
    with REGISTRY.open('r', encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            if not args.all:
                if not str(r.get('run_id', '')).startswith('v2_'):
                    continue
                if str(r.get('status')) == 'legacy':
                    continue
            rows.append(r)

    # queue status
    q_total = q_done = q_running = 0
    pending = []
    if QUEUE.exists():
        q = yaml.safe_load(QUEUE.read_text(encoding='utf-8')) or {}
        by_id = {r['run_id']: r for r in rows}
        for run in q.get('runs') or []:
            rid = str(run.get('id'))
            q_total += 1
            st = by_id.get(rid, {}).get('status', 'pending')
            if st == 'done':
                q_done += 1
            elif st == 'running':
                q_running += 1
            else:
                pending.append(rid)

    lines = []
    lines.append('# paper_v2 results summary')
    lines.append('')
    if QUEUE.exists():
        lines.append(f'Queue status: done {q_done}/{q_total}, running {q_running}, pending {len(pending)}')
        if pending:
            lines.append('Pending: ' + ', '.join(pending))
        lines.append('')
    lines.append('## Per-run results (val best)')
    lines.append('')
    lines.append('| ' + ' | '.join(HEADER) + ' |')
    lines.append('|' + '|'.join(['---'] * len(HEADER)) + '|')
    for r in sorted(rows, key=lambda x: x['run_id']):
        vals = [r.get(k, '') for k in HEADER]
        vals[HEADER.index('best_val_AP')] = fmt(r.get('best_val_AP'))
        vals[HEADER.index('best_val_AP50')] = fmt(r.get('best_val_AP50'))
        vals[HEADER.index('best_val_AP75')] = fmt(r.get('best_val_AP75'))
        vals[HEADER.index('best_val_AR100')] = fmt(r.get('best_val_AR100'))
        vals[HEADER.index('n_parameters')] = str(r.get('n_parameters') or '-')
        vals[HEADER.index('mean_epoch_time_sec')] = fmt(r.get('mean_epoch_time_sec'), 1)
        lines.append('| ' + ' | '.join(str(v) for v in vals) + ' |')
    lines.append('')

    # grouped seed statistics (only done runs; completed seeds only)
    groups = defaultdict(list)
    for r in rows:
        if r.get('status') != 'done':
            continue
        groups[group_name(r['run_id'])].append(r)
    lines.append('## Grouped statistics (done runs, mean ± sample std over available seeds)')
    lines.append('')
    lines.append('| group | n | ' + ' | '.join(['AP', 'AP50', 'AP75', 'AR100']) + ' |')
    lines.append('|---|---:|' + '|'.join(['---'] * 4) + '|')
    base_stats = None
    for g in sorted(groups):
        rs = groups[g]
        cells = []
        stats = {}
        for m in METRICS:
            xs = [float(r[m]) for r in rs if r.get(m) not in (None, '')]
            if not xs:
                cells.append('-'); stats[m] = None; continue
            mean = sum(xs) / len(xs)
            std = (sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else 0.0
            cells.append(f'{mean:.4f} ± {std:.4f}')
            stats[m] = (mean, std, len(xs))
        lines.append(f'| {g} | {len(rs)} | ' + ' | '.join(cells) + ' |')
        if g == 'v2_base':
            base_stats = stats
    lines.append('')

    if base_stats and base_stats.get('best_val_AP'):
        b = base_stats['best_val_AP'][0]
        lines.append('## Delta AP vs v2_base group mean (available seeds only)')
        lines.append('')
        lines.append('| group | n_seeds | ΔAP | ΔAP50 | ΔAP75 | ΔAR100 |')
        lines.append('|---|---:|---:|---:|---:|---:|')
        for g in sorted(groups):
            if g == 'v2_base':
                continue
            stats = {}
            for m in METRICS:
                xs = [float(r[m]) for r in groups[g] if r.get(m) not in (None, '')]
                stats[m] = (sum(xs) / len(xs)) if xs else None
            def d(m):
                if stats.get(m) is None or base_stats.get(m) is None:
                    return '-'
                return f'{stats[m] - base_stats[m][0]:+.4f}'
            lines.append(f'| {g} | {len(groups[g])} | {d("best_val_AP")} | {d("best_val_AP50")} | {d("best_val_AP75")} | {d("best_val_AR100")} |')
        lines.append('')

    text = '\n'.join(lines)
    print(text)
    if args.out:
        out = Path(args.out)
        if not out.is_absolute():
            out = ROOT / out
        out.write_text(text + '\n', encoding='utf-8')
        print(f'\n[written] {out.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
