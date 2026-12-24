#!/usr/bin/env python3
"""Validate that each subset JSON's `file_name` exists under its subset directory.

Usage: python3 scripts/validate_splits.py
"""
import json
from pathlib import Path
import os


# detect packaging_result location
BASE_CAND1 = Path(__file__).resolve().parents[1] / "VMamba" / "imagedata" / "firedata" / "packaging_result"
BASE_CAND2 = Path(__file__).resolve().parents[1] / "VMamba" / "imagedata" / "packaging_result"

if BASE_CAND1.exists():
    BASE = BASE_CAND1
else:
    BASE = BASE_CAND2


def load_json(p: Path):
    if not p.exists():
        return None
    with p.open('r', encoding='utf-8') as f:
        return json.load(f)


def validate_subset(sub: str):
    ann_p = BASE / sub / 'annotations.json'
    if not ann_p.exists():
        print(f"{sub}: annotations.json not found: {ann_p}")
        return None
    data = load_json(ann_p)
    images = data.get('images', [])
    missing = []
    # candidate image directories to search under each subset
    candidate_dirs = [BASE / sub, BASE / sub / 'JPEGImages_resized', BASE / sub / 'JPEGImages', BASE / sub / 'images', BASE]

    for im in images:
        fn = im.get('file_name')
        if not fn:
            missing.append((None, 'no file_name'))
            continue

        # If JSON already contains an absolute path, accept it if it exists
        if os.path.isabs(fn):
            if Path(fn).exists():
                continue

        # Try several candidate locations: the raw `file_name`, and its basename
        bn = Path(fn).name
        found = False
        tried = []
        for d in candidate_dirs:
            tried.append(str(d / fn))
            if (d / fn).exists():
                found = True
                break
            tried.append(str(d / bn))
            if (d / bn).exists():
                found = True
                break

        if not found:
            # report first tried path as representative
            rep = tried[0] if tried else str(BASE / sub / fn)
            missing.append((fn, rep))
    return missing


def main():
    print('Using BASE:', BASE)
    results = {}
    for s in ['train', 'val', 'test']:
        m = validate_subset(s)
        if m is None:
            results[s] = None
        else:
            results[s] = m

    total_missing = 0
    for s, m in results.items():
        if m is None:
            print(f"{s}: no annotations to check")
            continue
        print(f"{s}: checked {len(m)} missing entries")
        total_missing += len(m)
        if len(m) > 0:
            print(f"  First 50 missing for {s}:")
            for i, (fn, path) in enumerate(m[:50], 1):
                print(f"   {i}. file_name={fn} expected_path={path}")

    print('Total missing files across splits:', total_missing)


if __name__ == '__main__':
    main()
