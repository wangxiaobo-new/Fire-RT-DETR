#!/usr/bin/env python3
"""
Resize (letterbox) COCO images and update annotations.

Usage:
  python scripts/resize_coco_folder.py --images-dir <images_dir> --ann-file <annotations.json> --out-dir <out_dir> --size 512 512

Outputs resized images under `<out_dir>/images/` and writes updated annotations to `<out_dir>/annotations.json`.
"""
import argparse
import json
import os
from pathlib import Path
from PIL import Image


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--images-dir', required=True)
    p.add_argument('--ann-file', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--size', nargs=2, type=int, default=[512, 512])
    return p.parse_args()


def letterbox_image(img: Image.Image, target_w: int, target_h: int):
    orig_w, orig_h = img.size
    scale = min(target_w / orig_w, target_h / orig_h)
    new_w = int(orig_w * scale)
    new_h = int(orig_h * scale)
    pad_w = target_w - new_w
    pad_h = target_h - new_h
    pad_left = pad_w // 2
    pad_top = pad_h // 2
    img_resized = img.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new('RGB', (target_w, target_h), (0, 0, 0))
    canvas.paste(img_resized, (pad_left, pad_top))
    return canvas, (scale, pad_left, pad_top, orig_w, orig_h)


def main():
    args = parse_args()
    images_dir = Path(args.images_dir)
    ann_file = Path(args.ann_file)
    out_dir = Path(args.out_dir)
    target_w, target_h = args.size

    if not images_dir.exists():
        raise SystemExit('images dir not found: ' + str(images_dir))
    if not ann_file.exists():
        raise SystemExit('ann file not found: ' + str(ann_file))

    data = json.load(open(ann_file, 'r', encoding='utf-8'))
    images = data.get('images', [])
    annotations = data.get('annotations', [])
    categories = data.get('categories', [])

    out_images_dir = out_dir / 'images'
    out_images_dir.mkdir(parents=True, exist_ok=True)

    transform_map = {}
    new_images = []

    for im in images:
        fn = im.get('file_name')
        if not fn:
            continue
        src = images_dir / fn
        # try basename if not found
        if not src.exists():
            src = images_dir / os.path.basename(fn)
        if not src.exists():
            print('missing image', src)
            continue
        try:
            img = Image.open(src).convert('RGB')
        except Exception as e:
            print('open error', src, e)
            continue

        canvas, (scale, pad_left, pad_top, orig_w, orig_h) = letterbox_image(img, target_w, target_h)
        out_name = os.path.basename(fn)
        out_path = out_images_dir / out_name
        canvas.save(out_path)

        new_im = im.copy()
        new_im['width'] = target_w
        new_im['height'] = target_h
        new_im['file_name'] = os.path.join('images', out_name)
        new_images.append(new_im)
        transform_map[im['id']] = (scale, pad_left, pad_top)

    # update annotations
    new_anns = []
    next_ann = 1
    for an in annotations:
        img_id = an.get('image_id')
        if img_id not in transform_map:
            continue
        scale, pad_left, pad_top = transform_map[img_id]
        x, y, w, h = an.get('bbox', [0, 0, 0, 0])
        nx = x * scale + pad_left
        ny = y * scale + pad_top
        nw = w * scale
        nh = h * scale
        an2 = an.copy()
        an2['id'] = next_ann
        an2['image_id'] = img_id
        an2['bbox'] = [nx, ny, nw, nh]
        an2['area'] = float(max(0.0, nw * nh))
        new_anns.append(an2)
        next_ann += 1

    out_coco = {
        'info': data.get('info', {}),
        'licenses': data.get('licenses', []),
        'categories': categories,
        'images': new_images,
        'annotations': new_anns,
    }

    out_ann = out_dir / 'annotations.json'
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_ann, 'w', encoding='utf-8') as f:
        json.dump(out_coco, f, ensure_ascii=False, indent=2)

    print('Wrote', out_ann)
    print('processed images', len(new_images), 'annotations', len(new_anns))


if __name__ == '__main__':
    main()
