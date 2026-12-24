#!/usr/bin/env python3
import os, sys, json, argparse
import xml.etree.ElementTree as ET
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--ann_dir', required=True, help='目录，包含 VOC xml 文件（示例: VMamba/imagedata/firedata/fire_label）')
parser.add_argument('--img_dir', required=True, help='图片目录（示例: VMamba/imagedata/firedata/fire）')
parser.add_argument('--out', required=True, help='输出 COCO json 路径（示例: VMamba/imagedata/firedata/instances_fire.json）')
args = parser.parse_args()

ann_dir = Path(args.ann_dir)
img_dir = Path(args.img_dir)
out_path = Path(args.out)

images = []
annotations = []
categories = {}
ann_id = 1
img_id = 1

# build set of actual image basenames for tolerant matching
actual_imgs = {p.name: p for p in img_dir.iterdir() if p.is_file()}

def find_image(name):
    if name in actual_imgs:
        return actual_imgs[name].name
    alt = name.replace(' ', '')
    if alt in actual_imgs:
        return actual_imgs[alt].name
    alt2 = name.replace(' ', '_')
    if alt2 in actual_imgs:
        return actual_imgs[alt2].name
    if name.strip('"').strip("'") in actual_imgs:
        return actual_imgs[name.strip('"').strip("'")].name
    return None

for xmlf in sorted(ann_dir.glob('*.xml')):
    try:
        tree = ET.parse(xmlf)
        root = tree.getroot()
    except Exception as e:
        print('skip (not xml):', xmlf, e)
        continue
    # VOC root expected <annotation>
    fname = root.findtext('filename') or xmlf.stem
    matched = find_image(fname)
    if matched is None:
        alt = fname.replace(' ', '')
        matched = find_image(alt)
    if matched is None:
        print('WARNING: image file not found for', fname, 'xml=', xmlf.name)
        continue
    # image size
    sz = root.find('size')
    if sz is not None:
        try:
            width = int(sz.findtext('width') or 0)
            height = int(sz.findtext('height') or 0)
            depth = int(sz.findtext('depth') or 3)
        except Exception:
            width = 0; height = 0; depth = 3
    else:
        width = 0; height = 0; depth = 3
    images.append({
        'id': img_id,
        'width': width,
        'height': height,
        'file_name': matched,
        'attributes': {}
    })
    for obj in root.findall('object'):
        name = obj.findtext('name')
        if name not in categories:
            categories[name] = len(categories) + 1
        cat_id = categories[name]
        bb = obj.find('bndbox')
        if bb is None:
            continue
        try:
            xmin = float(bb.findtext('xmin'))
            ymin = float(bb.findtext('ymin'))
            xmax = float(bb.findtext('xmax'))
            ymax = float(bb.findtext('ymax'))
        except Exception:
            continue
        w = xmax - xmin
        h = ymax - ymin
        ann = {
            'id': ann_id,
            'image_id': img_id,
            'category_id': cat_id,
            'bbox': [xmin, ymin, w, h],
            'area': w * h,
            'iscrowd': 0,
            'attributes': {}
        }
        annotations.append(ann)
        ann_id += 1
    img_id += 1

cats = []
for name, cid in categories.items():
    cats.append({'id': cid, 'name': name, 'supercategory': '', 'attributes': []})

coco = {
    'images': images,
    'annotations': annotations,
    'categories': cats,
    'info': {},
    'licenses': []
}

out_path.parent.mkdir(parents=True, exist_ok=True)
json.dump(coco, open(out_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
print('Wrote', out_path, 'images:', len(images), 'anns:', len(annotations), 'cats:', len(cats))
