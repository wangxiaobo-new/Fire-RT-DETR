#!/usr/bin/env python3
"""
计算并可视化数据集中目标检测边界框的宽/高分布（2D 热力图）

用法示例：
python tools/analysis/bbox_size_distribution.py \
  --coco /home/wxb/mamba-main/VMamba/imagedata/newdata/test/annotations_for_training.json \
  --bins 128 --normalized --out outputs/bbox_heatmap

输出：
- heatmap 图像文件（PNG）
- JSON 文件（相同前缀）包含宽/高统计量
"""
import argparse
import json
import os

import numpy as np
import matplotlib.pyplot as plt


def load_coco_annotations(coco_json_path):
    with open(coco_json_path, 'r') as f:
        coco = json.load(f)

    images = {img['id']: img for img in coco.get('images', [])}
    annotations = coco.get('annotations', [])
    return images, annotations


def collect_bbox_sizes(images, annotations, normalized=False):
    widths = []
    heights = []
    for ann in annotations:
        bbox = ann.get('bbox')  # [x, y, w, h] in pixels
        if not bbox or len(bbox) < 4:
            continue
        w = float(bbox[2])
        h = float(bbox[3])
        if normalized:
            img_id = ann.get('image_id')
            img_info = images.get(img_id)
            if img_info is None:
                # skip if no image size info
                continue
            img_w = float(img_info.get('width', 1))
            img_h = float(img_info.get('height', 1))
            if img_w <= 0 or img_h <= 0:
                continue
            w = w / img_w
            h = h / img_h
        widths.append(w)
        heights.append(h)
    return np.array(widths, dtype=float), np.array(heights, dtype=float)


def make_heatmap(widths, heights, bins=128, log_scale=False):
    # Optionally take log to compress dynamic range
    if log_scale:
        # avoid log(0)
        widths = np.clip(widths, 1e-6, None)
        heights = np.clip(heights, 1e-6, None)
        widths = np.log10(widths)
        heights = np.log10(heights)

    H, xedges, yedges = np.histogram2d(widths, heights, bins=bins)
    H = H.T  # for correct orientation when plotting
    extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
    return H, extent, (xedges, yedges)


def plot_and_save(H, extent, xedges, yedges, out_prefix, xlabel, ylabel, cmap='magma'):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(H, origin='lower', extent=extent, aspect='auto', cmap=cmap)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label('count')
    ax.set_title('BBox size 2D distribution')
    out_png = out_prefix + '.png'
    os.makedirs(os.path.dirname(out_png) or '.', exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return out_png


def save_stats(widths, heights, out_prefix):
    stats = {}
    for name, arr in [('width', widths), ('height', heights)]:
        if arr.size == 0:
            stats[name] = None
            continue
        stats[name] = {
            'mean': float(np.mean(arr)),
            'median': float(np.median(arr)),
            'std': float(np.std(arr)),
            'p25': float(np.percentile(arr, 25)),
            'p75': float(np.percentile(arr, 75)),
            'min': float(np.min(arr)),
            'max': float(np.max(arr)),
        }

    # aspect ratio stats (w/h)
    if widths.size and heights.size:
        safe_h = np.where(heights == 0, 1e-6, heights)
        ar = widths / safe_h
        stats['aspect_ratio'] = {
            'mean': float(np.mean(ar)),
            'median': float(np.median(ar)),
            'p25': float(np.percentile(ar, 25)),
            'p75': float(np.percentile(ar, 75)),
        }

    out_json = out_prefix + '_stats.json'
    os.makedirs(os.path.dirname(out_json) or '.', exist_ok=True)
    with open(out_json, 'w') as f:
        json.dump(stats, f, indent=2)
    return out_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--coco', required=True, help='COCO annotations json')
    parser.add_argument('--bins', type=int, default=128)
    parser.add_argument('--normalized', action='store_true', help='Use normalized widths/heights (0..1)')
    parser.add_argument('--log', action='store_true', help='Take log10 of widths/heights before heatmap')
    parser.add_argument('--out', default='bbox_size_distribution', help='Output file prefix')
    args = parser.parse_args()

    images, annotations = load_coco_annotations(args.coco)
    widths, heights = collect_bbox_sizes(images, annotations, normalized=args.normalized)

    if widths.size == 0:
        print('No bounding boxes found. Check the COCO json file and annotations format.')
        return

    H, extent, (xedges, yedges) = make_heatmap(widths, heights, bins=args.bins, log_scale=args.log)

    xlabel = 'width (normalized)' if args.normalized else 'width (px)'
    ylabel = 'height (normalized)' if args.normalized else 'height (px)'
    out_png = plot_and_save(H, extent, xedges, yedges, args.out, xlabel, ylabel)
    out_json = save_stats(widths, heights, args.out)

    print(f'Heatmap saved: {out_png}')
    print(f'Stats saved: {out_json}')


if __name__ == '__main__':
    main()
