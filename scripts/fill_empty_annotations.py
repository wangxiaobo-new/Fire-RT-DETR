#!/usr/bin/env python3
"""
Add placeholder annotations for COCO images that have no annotations.

Behavior:
- If no category with id 0 exists, add category {"id":0, "name":"no_label"}.
- For each image without annotations, add one annotation with:
    - bbox: [0,0,0,0]
    - area: 0.0
    - iscrowd: 0
    - category_id: 0
    - extra field: "empty_annotation": true

Usage:
  python scripts/fill_empty_annotations.py --in /path/annotations.json --out /path/annotations_filled.json

This is safer than modifying the original file in-place by default.
"""
import argparse
import json
import os
from collections import defaultdict


def parse_args():
    p = argparse.ArgumentParser(description='Fill empty annotations for COCO json')
    p.add_argument('--in', dest='infile', required=True, help='Input COCO json')
    p.add_argument('--out', dest='out', required=False, help='Output COCO json (defaults to infile_filled.json)')
    p.add_argument('--inplace', action='store_true', help='Overwrite input file')
    return p.parse_args()


def main():
    args = parse_args()
    infile = args.infile
    outfile = args.out or (infile.replace('.json', '') + '_filled.json')

    data = json.load(open(infile, 'r', encoding='utf-8'))
    images = data.get('images', [])
    annotations = data.get('annotations', [])
    categories = data.get('categories', [])

    # build set of image ids that have annotations
    img_has_ann = set([ann['image_id'] for ann in annotations])

    # ensure category id 0 exists
    cat_ids = {c['id'] for c in categories}
    if 0 not in cat_ids:
        categories.insert(0, {'id': 0, 'name': 'no_label'})

    # compute next annotation id
    next_ann_id = max([ann.get('id', 0) for ann in annotations]) + 1 if annotations else 1

    added = 0
    for img in images:
        if img['id'] in img_has_ann:
            continue
        ann = {
            'id': next_ann_id,
            'image_id': img['id'],
            'category_id': 0,
            'bbox': [0.0, 0.0, 0.0, 0.0],
            'area': 0.0,
            'iscrowd': 0,
            'empty_annotation': True,
        }
        annotations.append(ann)
        next_ann_id += 1
        added += 1

    data['annotations'] = annotations
    data['categories'] = categories

    json.dump(data, open(outfile, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'Wrote {outfile} (added {added} placeholder annotations)')


if __name__ == '__main__':
    main()
