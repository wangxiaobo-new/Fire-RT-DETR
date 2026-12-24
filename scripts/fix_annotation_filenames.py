#!/usr/bin/env python3
"""Fix annotations.json file_name fields by stripping directory prefixes.

It will:
 - For each subset in train/val/test under packaging_result, backup annotations.json -> annotations.json.orig
 - Replace each image entry's `file_name` with its basename (os.path.basename)
 - Save fixed annotations.json and report any missing image files
"""
import json
import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_CAND1 = REPO_ROOT / 'VMamba' / 'imagedata' / 'firedata' / 'packaging_result'
BASE_CAND2 = REPO_ROOT / 'VMamba' / 'imagedata' / 'packaging_result'
BASE = BASE_CAND1 if BASE_CAND1.exists() else BASE_CAND2

def load_json(p: Path):
    with p.open('r', encoding='utf-8') as f:
        return json.load(f)

def save_json(obj, p: Path):
    with p.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def fix_subset(sub: str):
    ann_p = BASE / sub / 'annotations.json'
    if not ann_p.exists():
        print(f"{sub}: annotations.json not found, skipping")
        return

    bak = ann_p.with_suffix('.json.orig')
    if not bak.exists():
        bak.write_text(ann_p.read_text(encoding='utf-8'), encoding='utf-8')

    data = load_json(bak)
    imgs = data.get('images', [])
    missing = []
    for im in imgs:
        fn = im.get('file_name')
        if not fn:
            continue
        base = os.path.basename(fn)
        im['file_name'] = base
        # verify file exists under expected folder
        img_path = BASE / sub / 'JPEGImages_resized' / base
        if not img_path.exists():
            # try original JPEGImages
            if not (BASE / sub / 'JPEGImages' / base).exists():
                missing.append(str(img_path))

    # save updated annotations.json
    save_json(data, ann_p)
    print(f"{sub}: processed images={len(imgs)} missing_files_reported={len(missing)}")
    if missing:
        print(' First 50 missing:')
        for m in missing[:50]:
            print('  -', m)

def main():
    print('BASE:', BASE)
    for s in ['train','val','test']:
        fix_subset(s)

if __name__ == '__main__':
    main()
