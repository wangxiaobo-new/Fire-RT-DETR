#!/usr/bin/env python3
"""
Split a COCO dataset (given images dir + annotations.json) into train/val/test.

Usage:
  python scripts/split_coco.py --images-dir <images_dir> --ann-file <annotations.json> --out-root <out_root> [--seed 42] [--ratios 0.8 0.1 0.1]

This will create `<out_root>/train`, `.../val`, `.../test` directories and copy images and write `annotations.json` for each split.
"""
import argparse
import json
import random
import shutil
from pathlib import Path
import os


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--images-dir', required=True)
    p.add_argument('--ann-file', required=True)
    p.add_argument('--out-root', required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--ratios', nargs=3, type=float, default=[0.8, 0.1, 0.1])
    return p.parse_args()


def resolve_src(images_dir: Path, file_name: str):
    # Try images_dir / file_name, then images_dir / basename(file_name)
    p1 = images_dir / file_name
    if p1.exists():
        return p1
    p2 = images_dir / os.path.basename(file_name)
    if p2.exists():
        return p2
    # fallback to basename path (may not exist) to keep behavior predictable
    return p2


def build_split(merged, ids_set):
    imgs = []
    for im in merged.get('images', []):
        if im.get('id') in ids_set:
            nim = im.copy()
            # normalize file_name to basename so split folders are flat
            if 'file_name' in nim and nim['file_name']:
                nim['file_name'] = os.path.basename(nim['file_name'])
            imgs.append(nim)
    anns = [an for an in merged.get('annotations', []) if an.get('image_id') in ids_set]
    # reindex ann ids
    new_anns = []
    for i, an in enumerate(anns, start=1):
        na = an.copy()
        na['id'] = i
        new_anns.append(na)
    out = {
        'info': merged.get('info', {}),
        'licenses': merged.get('licenses', []),
        'categories': merged.get('categories', []),
        'images': imgs,
        'annotations': new_anns,
    }
    return out, imgs, new_anns


def main():
    args = parse_args()
    images_dir = Path(args.images_dir)
    ann_file = Path(args.ann_file)
    out_root = Path(args.out_root)
    random.seed(args.seed)

    if not images_dir.exists():
        raise SystemExit('images dir not found: ' + str(images_dir))
    if not ann_file.exists():
        raise SystemExit('ann file not found: ' + str(ann_file))

    merged = json.load(open(ann_file, 'r', encoding='utf-8'))
    images = merged.get('images', [])

    if not images:
        raise SystemExit('no images in annotation file')

    imgs_shuffled = images.copy()
    random.shuffle(imgs_shuffled)

    n = len(imgs_shuffled)
    r_train, r_val, r_test = args.ratios
    n_train = int(n * r_train)
    n_val = int(n * r_val)
    n_test = n - n_train - n_val

    train_imgs = imgs_shuffled[:n_train]
    val_imgs = imgs_shuffled[n_train:n_train + n_val]
    test_imgs = imgs_shuffled[n_train + n_val:]

    splits = [('train', train_imgs), ('val', val_imgs), ('test', test_imgs)]

    for name, imgs in splits:
        dest = out_root / name
        for im in imgs:
            fn = im.get('file_name')
            if not fn:
                continue
            src = resolve_src(images_dir, fn)
            # copy into split/<name>/ directory using basename to avoid nested images/images
            dst = dest / os.path.basename(fn)
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(src, dst)
            except Exception as e:
                print('copy failed', src, '->', dst, e)

    # build jsons
    train_json, train_imgs_list, train_anns = build_split(merged, set(im['id'] for im in train_imgs))
    val_json, val_imgs_list, val_anns = build_split(merged, set(im['id'] for im in val_imgs))
    test_json, test_imgs_list, test_anns = build_split(merged, set(im['id'] for im in test_imgs))

    out_root.mkdir(parents=True, exist_ok=True)
    json.dump(train_json, open(out_root / 'train' / 'annotations.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    json.dump(val_json, open(out_root / 'val' / 'annotations.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    json.dump(test_json, open(out_root / 'test' / 'annotations.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    summary = {
        'total_images': n,
        'train_images': len(train_imgs),
        'val_images': len(val_imgs),
        'test_images': len(test_imgs),
        'train_annotations': len(train_anns),
        'val_annotations': len(val_anns),
        'test_annotations': len(test_anns),
    }
    json.dump(summary, open(out_root / 'split_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print('Split complete', summary)


if __name__ == '__main__':
    main()
