#!/usr/bin/env python3
"""
Augment COCO-format dataset images and annotations.

Usage:
    python scripts/augment_coco.py \
        --coco-json /path/to/instances.json \
        --images-dir /path/to/images \
        --out-dir /path/to/out --aug-per-image 3

Requirements:
    pip install albumentations opencv-python tqdm numpy

The script writes augmented images into `<out-dir>/images/` and an
updated COCO json at `<out-dir>/annotations_aug.json`.

中文说明：
- 使用的主要增强手段（均通过 albumentations 实现）：
    - 翻转：`HorizontalFlip`, `VerticalFlip`（概率组合），用于左右/上下镜像。
    - 几何变换：`ShiftScaleRotate`（平移/缩放/旋转），用于模拟视角和尺寸变化。
    - 亮度/对比度：`RandomBrightnessContrast`，用于光照变化模拟。
    - 颜色扰动：`HueSaturationValue`，用于颜色/饱和度微调。
    - 噪声与模糊：`GaussNoise`, `MotionBlur`, `MedianBlur`, `Blur`，用于模拟传感器噪声和运动模糊。
    - 组合策略：使用 `OneOf` 随机选择某些增强以增加多样性。

- 注意事项：
    - 保持边界框同步：使用 `bbox_params` 指定 `format='coco'`，并传入 `category_ids` 以便同时变换标签。
    - 如果增强导致没有有效 bbox（例如裁剪掉全部目标），脚本会跳过该增强样本以避免生成无标注图像。
    - 输出会复制原始图片元信息到新 json，并为每个增强图分配新的 `image_id` 和 `annotation id`。
"""
import os
import sys
import json
import argparse
import random
from collections import defaultdict

import cv2
import numpy as np
from tqdm import tqdm
import albumentations as A


def build_transform(seed=None):
    transforms = A.Compose([
        A.OneOf([
            A.HorizontalFlip(p=1.0),
            A.VerticalFlip(p=1.0),
            A.NoOp()
        ], p=0.4),
        A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.15, rotate_limit=25, p=0.6, border_mode=cv2.BORDER_CONSTANT),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.6),
        A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=20, val_shift_limit=15, p=0.5),
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0)),
            A.MotionBlur(blur_limit=5),
            A.MedianBlur(blur_limit=3),
            A.Blur(blur_limit=3),
        ], p=0.3),
    ], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids']))

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    return transforms


def load_coco(coco_json_path):
    with open(coco_json_path, 'r', encoding='utf-8') as f:
        coco = json.load(f)
    images = coco.get('images', [])
    annotations = coco.get('annotations', [])
    categories = coco.get('categories', [])
    anns_by_image = defaultdict(list)
    for ann in annotations:
        anns_by_image[ann['image_id']].append(ann)
    return coco, images, anns_by_image, categories


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def resolve_image_path(images_dir, file_name):
    """尝试解析图片的实际路径：
    优先使用 images_dir + file_name，其次尝试 images_dir + basename(file_name)。
    返回第一个存在的路径或第一个组合路径（供后续存在检查）。
    """
    # 直接拼接（处理 file_name 可能包含子目录的情况）
    p1 = os.path.join(images_dir, file_name)
    if os.path.exists(p1):
        return p1
    # 次选：只取 basename
    p2 = os.path.join(images_dir, os.path.basename(file_name))
    if os.path.exists(p2):
        return p2
    # 返回首选路径以便上层能做存在性检查
    return p1


def augment_dataset(coco_json, images_dir, out_dir, aug_per_image=3, seed=None):
    coco, images, anns_by_image, categories = load_coco(coco_json)

    out_images_dir = os.path.join(out_dir, 'images')
    ensure_dir(out_images_dir)

    out_annotations = {
        'info': coco.get('info', {}),
        'licenses': coco.get('licenses', []),
        'images': [],
        'annotations': [],
        'categories': categories,
    }

    transforms = build_transform(seed)

    # prepare id counters
    next_image_id = max([img['id'] for img in images]) + 1 if images else 1
    next_ann_id = max([ann['id'] for ann in coco.get('annotations', [])]) + 1 if coco.get('annotations') else 1

    # copy original images metadata into output (optionally keep originals)
    # We'll also copy original image files into out/images for completeness
    for img in tqdm(images, desc='Copying originals'):
        src_path = resolve_image_path(images_dir, img['file_name'])
        dst_path = os.path.join(out_images_dir, img['file_name'])
        ensure_dir(os.path.dirname(dst_path))
        if os.path.exists(src_path):
            if not os.path.exists(dst_path):
                try:
                    cv2.imwrite(dst_path, cv2.imread(src_path))
                except Exception:
                    # fallback to simple copy
                    import shutil
                    shutil.copy(src_path, dst_path)
        out_annotations['images'].append(img)
        # copy original annotations for this image (preserve ids)
        for ann in anns_by_image.get(img['id'], []):
            out_annotations['annotations'].append(ann)

    # For each image, generate augmentations
    for img in tqdm(images, desc='Augmenting images'):
        img_id = img['id']
        file_name = img['file_name']
        src_path = resolve_image_path(images_dir, file_name)
        if not os.path.exists(src_path):
            continue
        image = cv2.imread(src_path)
        if image is None:
            continue

        # collect bboxes and labels in coco format [x,y,w,h]
        orig_anns = anns_by_image.get(img_id, [])
        bboxes = []
        category_ids = []
        ann_map = []
        for ann in orig_anns:
            # skip weird boxes
            bbox = ann.get('bbox', None)
            if bbox and bbox[2] > 0 and bbox[3] > 0:
                bboxes.append([float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])])
                category_ids.append(int(ann['category_id']))
                ann_map.append(ann)

        for i in range(aug_per_image):
            if len(bboxes) == 0:
                # No boxes to transform — still possible to augment image, but skipping to avoid unlabeled images
                continue

            augmented = transforms(image=image, bboxes=bboxes, category_ids=category_ids)
            aug_bboxes = augmented.get('bboxes', [])
            aug_category_ids = augmented.get('category_ids', [])
            aug_image = augmented.get('image')

            if not aug_bboxes:
                # If augmentation removed all boxes, skip
                continue

            new_file_name = f"{os.path.splitext(file_name)[0]}_aug_{i}.jpg"
            out_path = os.path.join(out_images_dir, new_file_name)
            # ensure parent dir exists then save image as JPEG
            ensure_dir(os.path.dirname(out_path))
            cv2.imwrite(out_path, aug_image)

            new_image_entry = {
                'id': next_image_id,
                'width': int(aug_image.shape[1]),
                'height': int(aug_image.shape[0]),
                'file_name': new_file_name,
            }
            out_annotations['images'].append(new_image_entry)

            # add transformed annotations
            for bbox, cid in zip(aug_bboxes, aug_category_ids):
                x, y, w, h = bbox
                if w <= 0 or h <= 0:
                    continue
                ann = {
                    'id': next_ann_id,
                    'image_id': next_image_id,
                    'category_id': int(cid),
                    'bbox': [float(x), float(y), float(w), float(h)],
                    'area': float(max(0.0, w * h)),
                    'iscrowd': 0,
                }
                out_annotations['annotations'].append(ann)
                next_ann_id += 1

            next_image_id += 1

    # write output json
    out_json_path = os.path.join(out_dir, 'annotations_aug.json')
    ensure_dir(os.path.dirname(out_json_path) or '.')
    with open(out_json_path, 'w', encoding='utf-8') as f:
        json.dump(out_annotations, f, ensure_ascii=False, indent=2)

    print('Wrote', out_json_path)


def parse_args():
    p = argparse.ArgumentParser(description='Augment COCO dataset images/annotations')
    p.add_argument('--coco-json', required=True, help='Path to COCO json file')
    p.add_argument('--images-dir', required=True, help='Directory with original images')
    p.add_argument('--out-dir', required=True, help='Output directory to write augmented images and json')
    p.add_argument('--aug-per-image', type=int, default=2, help='Number of augmented variants per image')
    p.add_argument('--seed', type=int, default=None, help='Random seed')
    return p.parse_args()


def main():
    args = parse_args()
    augment_dataset(args.coco_json, args.images_dir, args.out_dir, args.aug_per_image, args.seed)


if __name__ == '__main__':
    main()
