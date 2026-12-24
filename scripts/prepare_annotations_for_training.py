#!/usr/bin/env python3
"""Prepare COCO annotations for training by removing placeholder/no_label entries.

Usage:
  python scripts/prepare_annotations_for_training.py --in <annotations.json> [--out <annotations_for_training.json>]

This will:
 - remove any annotation with `category_id == 0`
 - remove any category with `id == 0`
 - remap remaining category ids to 0-based contiguous ids and update annotations
 - write the result to the specified output path (defaults to same folder named annotations_for_training.json)
"""
import argparse
import json
from pathlib import Path


def prepare(in_path: Path, out_path: Path, remap: bool = False):
    data = json.load(open(in_path, 'r', encoding='utf-8'))

    cats = data.get('categories', [])
    anns = data.get('annotations', [])

    # filter out placeholder category id 0
    cats = [c for c in cats if c.get('id') != 0]
    removed_ann_count = 0
    new_anns = []
    for a in anns:
        if a.get('category_id') == 0:
            removed_ann_count += 1
            continue
        new_anns.append(a)

    if remap:
        # remap categories to 0-based contiguous ids (optional)
        old_ids = sorted({c['id'] for c in cats})
        id_map = {old: new for new, old in enumerate(old_ids)}

        for c in cats:
            c['id'] = id_map[c['id']]

        for a in new_anns:
            a['category_id'] = id_map[a['category_id']]

    # otherwise keep original category ids (recommended when loader does its own remapping)
    data['categories'] = cats
    data['annotations'] = new_anns

    json.dump(data, open(out_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'Wrote {out_path} — removed {removed_ann_count} placeholder annotations; classes: {len(cats)}; remap={remap}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--in', dest='infile', required=True)
    p.add_argument('--out', dest='outfile', required=False)
    p.add_argument('--remap', dest='remap', action='store_true', help='Remap remaining category ids to 0-based contiguous ids')
    args = p.parse_args()

    in_path = Path(args.infile)
    if not in_path.exists():
        raise SystemExit(f'infile not found: {in_path}')

    if args.outfile:
        out_path = Path(args.outfile)
    else:
        out_path = in_path.with_name('annotations_for_training.json')

    prepare(in_path, out_path, remap=args.remap)


if __name__ == '__main__':
    main()


#python3 scripts/prepare_annotations_for_training.py --in /home/wxb/mamba-main/VMamba/imagedata/packaging_result/aug_out_resized/split/test/annotations.json --out /home/wxb/mamba-main/VMamba/imagedata/packaging_result/aug_out_resized/split/test/annotations_for_#python3 scripts/prepare_annotations_for_training.py --in /home/wxb/mamba-main/VMamba/imagedata/packaging_result/aug_out_resized/split/test/annotations.json --out /home/wxb/mamba-main/VMamba/imagedata/packaging_result/aug_out_resized/split/test/annotations_for_test.json