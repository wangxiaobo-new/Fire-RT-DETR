#!/usr/bin/env python3
"""Shift COCO categories ids from 1-based to 0-based.

Usage:
  python3 scripts/shift_coco_to_zero.py /path/to/instances_default.json --backup

This script will create a backup with suffix `.bak` before overwriting.
"""
import argparse
import json
import shutil
from pathlib import Path


def shift_categories_to_zero(path: Path, backup: bool = True, out: Path = None):
    if not path.exists():
        raise SystemExit(f"File not found: {path}")

    with path.open('r', encoding='utf-8') as f:
        data = json.load(f)

    if 'categories' not in data:
        raise SystemExit('No "categories" key in JSON')

    cats = data['categories']
    if not cats:
        raise SystemExit('Empty categories')

    ids = [c.get('id', None) for c in cats]
    if any(i is None for i in ids):
        raise SystemExit('Some categories missing id')

    min_id = min(ids)
    # If categories already 0-based (min==0), do nothing
    if min_id == 0:
        print(f'{path}: categories already 0-based (min id == 0). No changes made.')
        return path

    shift = min_id  # typically 1

    # Build mapping old->new
    mapping = {old: old - shift for old in ids}

    # Update categories
    for c in cats:
        old = c['id']
        c['id'] = mapping[old]

    # Update annotations
    if 'annotations' in data and isinstance(data['annotations'], list):
        for ann in data['annotations']:
            if 'category_id' in ann:
                old = ann['category_id']
                if old in mapping:
                    ann['category_id'] = mapping[old]
                else:
                    # If annotation refers to an unexpected category id, leave it but warn
                    print(f'Warning: annotation refers to unknown category_id {old}')

    # Optional: if categories had contiguous ids starting at something>1 this will normalize

    # Backup
    if backup:
        bak = path.with_suffix(path.suffix + '.bak')
        shutil.copy2(path, bak)
        print(f'Backup written to: {bak}')

    out_path = out or path
    with out_path.open('w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f'Wrote updated COCO json to: {out_path}')
    return out_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('json', type=Path)
    p.add_argument('--no-backup', dest='backup', action='store_false')
    p.add_argument('--out', type=Path, default=None)
    args = p.parse_args()

    try:
        shift_categories_to_zero(args.json, backup=args.backup, out=args.out)
    except Exception as e:
        raise SystemExit(f'Error: {e}')


if __name__ == '__main__':
    main()
