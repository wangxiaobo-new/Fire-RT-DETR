#!/usr/bin/env python3
"""
tools/run_occlusion_test.py
---------------------------------
Merged and optimized occlusion-analysis tool.

This script combines the previous two utilities (running occlusion tests and
recomputing robust metrics) into a single, documented, and configurable CLI.

High-level behavior:
 - Parse CLI args (image dir, COCO annotation JSON, checkpoint, output dir, etc.)
 - Build backbone once and use repository utilities to extract features
 - For each annotated image:
     * build a binary flame mask from COCO annotations (polygons or bbox)
     * create an occluded image (fill mask with background color)
     * extract backbone/neck features for original and occluded images
     * fuse multi-scale maps into a single heatmap per image and save compressed npz
     * compute robust metrics (ReLU non-negative fused sums -> localization ratio and occlusion drop)
 - Save per-image records to CSV and summary boxplots

The file exposes well-documented functions so you can import and re-use them
from other scripts or a Hook.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import List, Tuple, Optional

import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

# ensure repo root on PYTHONPATH so we can import the visualizer API
sys.path.insert(0, os.getcwd())
from VMamba.analyze.visualize_backbone_features import (
    build_backbone,
    extract_feats_for_image,
    process_and_save_image,
)


def find_image_file(image_dir: str, fname: str) -> Optional[str]:
    """
    Find an image file path given a filename and a root image directory.

    Strategy (in order):
    1. If `fname` is an absolute path and exists, return it.
    2. Join `image_dir` + `fname` and check.
    3. Try basename match under `image_dir`.
    4. Walk `image_dir` and look for an exact basename match.

    Returns the resolved absolute path or None if not found.
    """
    if os.path.isabs(fname) and os.path.exists(fname):
        return fname
    p = os.path.join(image_dir, fname)
    if os.path.exists(p):
        return p
    b = os.path.basename(fname)
    p2 = os.path.join(image_dir, b)
    if os.path.exists(p2):
        return p2
    for root, _, files in os.walk(image_dir):
        for f in files:
            if f == b:
                return os.path.join(root, f)
    return None


def build_mask_for_image(img_path: str, ann_list: List[dict], out_size: Tuple[int, int]) -> np.ndarray:
    """
    Build a binary mask (numpy boolean array) for the given image
    using a list of COCO-style annotations.

    Supports polygon segmentation (list of polygons) and bbox (x,y,w,h).
    The returned mask is resized to `out_size` (H, W) using nearest neighbor.
    """
    img = Image.open(img_path).convert('RGB')
    W, H = img.size
    mask = Image.new('L', (W, H), 0)
    draw = ImageDraw.Draw(mask)
    for a in ann_list:
        seg = a.get('segmentation')
        if seg:
            # polygons: seg may be a list-of-lists
            if isinstance(seg, list):
                for poly in seg:
                    if isinstance(poly, list) and len(poly) >= 6:
                        poly_xy = [(poly[i], poly[i + 1]) for i in range(0, len(poly), 2)]
                        draw.polygon(poly_xy, fill=255)
            else:
                # RLE or other unsupported segmentation -> fallback to bbox
                bbox = a.get('bbox')
                if bbox:
                    x, y, w, h = bbox
                    draw.rectangle([x, y, x + w, y + h], fill=255)
        elif 'bbox' in a:
            x, y, w, h = a['bbox']
            draw.rectangle([x, y, x + w, y + h], fill=255)

    mask_resized = mask.resize((out_size[1], out_size[0]), resample=Image.NEAREST)
    mask_bin = np.array(mask_resized) > 0
    return mask_bin


def create_occluded_image(img_path: str, mask_bin_orig: np.ndarray, out_path: str) -> str:
    """
    Create an occluded version of `img_path` by filling the mask region (mask_bin_orig)
    with a background color computed from non-masked pixels.

    `mask_bin_orig` should be a boolean mask at the original image size.
    The occluded image is saved to `out_path` and the path is returned.
    """
    img = Image.open(img_path).convert('RGB')
    img_np = np.array(img)
    mask_np = mask_bin_orig.astype(bool)

    # If the mask covers almost the entire image, fill with black to avoid empty bg sample
    if mask_np.sum() >= img_np.shape[0] * img_np.shape[1] * 0.95:
        fill = (0, 0, 0)
    else:
        bg_pixels = img_np[~mask_np]
        if bg_pixels.size == 0:
            fill = (0, 0, 0)
        else:
            fill = tuple([int(x) for x in bg_pixels.mean(axis=0)])

    img_occ = img_np.copy()
    img_occ[mask_np] = fill
    Image.fromarray(img_occ).save(out_path)
    return out_path


def fused_map_from_feats(feat_list: List[torch.Tensor], out_size: Tuple[int, int]) -> np.ndarray:
    """
    Fuse a list of feature tensors into a single 2D heatmap.

    Strategy:
    - For each feature tensor (1, C, Hf, Wf): compute channel mean -> (Hf, Wf)
    - Upsample to out_size with bilinear interpolation
    - Stack and sum across levels to produce fused map (H, W)

    Returns a numpy array (float32) of shape out_size.
    """
    ups = []
    for f in feat_list:
        t = f[0].mean(dim=0, keepdim=True).unsqueeze(0)  # (1,1,Hf,Wf)
        t_up = F.interpolate(t, size=out_size, mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
        ups.append(t_up)
    stack = np.stack(ups, axis=0)
    fused = stack.sum(axis=0).astype('float32')
    return fused


def compute_metrics(fused_orig: np.ndarray, fused_occ: np.ndarray, mask: Optional[np.ndarray], eps: float = 1e-9) -> Tuple[float, float]:
    """
    Compute robust localization ratio and occlusion drop using non-negative fused maps.

    Steps:
    - Apply ReLU (clip negative values to zero) to both fused maps
    - Compute sums of positive activations
    - Localization ratio = sum_in_mask / sum_total (if mask present and sum_total > eps)
    - Occlusion drop = (sum_total_orig - sum_total_occ) / sum_total_orig

    Returns (loc_ratio, occlusion_drop). If mask is missing or sum_total_orig small, returns (nan, nan).
    """
    fo = np.clip(fused_orig, 0.0, None)
    fc = np.clip(fused_occ, 0.0, None)

    sum_fo = float(fo.sum())
    sum_fc = float(fc.sum())

    if mask is None or mask.sum() == 0 or sum_fo < eps:
        return float('nan'), float('nan')

    sum_in_fo = float(fo[mask].sum())
    loc = sum_in_fo / (sum_fo + eps)
    drop = (sum_fo - sum_fc) / (sum_fo + eps)
    return loc, drop


def save_fused_npz(output_dir: str, base: str, fused_orig: np.ndarray, fused_occ: np.ndarray) -> Tuple[str, str]:
    """Save fused numpy maps as compressed npz files for later inspection.

    Returns paths (npz_orig, npz_occ).
    """
    os.makedirs(output_dir, exist_ok=True)
    npz_orig = os.path.join(output_dir, f"{base}_fused_orig.npz")
    npz_occ = os.path.join(output_dir, f"{base}_fused_occ.npz")
    np.savez_compressed(npz_orig, fused=fused_orig.astype('float32'))
    np.savez_compressed(npz_occ, fused=fused_occ.astype('float32'))
    return npz_orig, npz_occ


def run_analysis(
    image_dir: str,
    ann_json: str,
    weights: Optional[str],
    output_dir: str,
    size: int = 224,
    device: str = 'cuda',
    max_images: Optional[int] = None,
    use_neck: bool = True,
    overlay: bool = True,
):
    """
    Run the occlusion analysis pipeline over a COCO-style dataset.

    This function orchestrates reading the annotation JSON, resolving image paths,
    building the backbone, creating occluded images, extracting features, fusing maps,
    computing metrics, saving artifacts (npz, overlays), and writing a CSV summary.
    """
    with open(ann_json, 'r') as f:
        anns = json.load(f)

    images = {img['id']: img for img in anns.get('images', [])}
    ann_by_img = {}
    for a in anns.get('annotations', []):
        ann_by_img.setdefault(a['image_id'], []).append(a)

    print('Building backbone, device=', device)
    try:
        model = build_backbone(weights=weights, device=device)
    except Exception as e:
        print('Warning: failed to load weights into backbone:', e)
        print('Falling back to backbone without weights')
        model = build_backbone(weights=None, device=device)

    rows = []
    processed = 0
    for img_id, img_meta in images.items():
        if max_images is not None and processed >= max_images:
            break
        if img_id not in ann_by_img:
            continue

        fname = img_meta.get('file_name') or img_meta.get('file')
        img_path = find_image_file(image_dir, fname)
        if img_path is None:
            print('Skipping (not found):', fname)
            continue

        ann_list = ann_by_img.get(img_id, [])
        if not ann_list:
            continue

        print('Processing', fname)

        # build mask at target size (H,W)
        mask_bin = build_mask_for_image(img_path, ann_list, out_size=(size, size))

        # prepare occluded image (mask at original image size)
        # build mask at original size for occlusion fill
        img_orig = Image.open(img_path).convert('RGB')
        mask_orig = Image.fromarray((mask_bin.astype('uint8') * 255)).resize(img_orig.size, resample=Image.NEAREST)
        mask_orig_np = np.array(mask_orig) > 0
        occ_basename = f"{os.path.splitext(os.path.basename(img_path))[0]}_occluded.png"
        occ_path = os.path.join(output_dir, occ_basename)
        create_occluded_image(img_path, mask_orig_np, occ_path)

        # extract feats for original and occluded
        try:
            feats_orig = extract_feats_for_image(model, img_path, size=size, device=device)
            feats_occ = extract_feats_for_image(model, occ_path, size=size, device=device)
        except Exception as e:
            print('Feature extraction failed for', fname, e)
            continue

        fused_orig = fused_map_from_feats(feats_orig, out_size=(size, size))
        fused_occ = fused_map_from_feats(feats_occ, out_size=(size, size))

        # save fused maps
        base = os.path.splitext(os.path.basename(img_path))[0]
        npz_orig, npz_occ = save_fused_npz(output_dir, base, fused_orig, fused_occ)

        # save compare heatmap PNG
        try:
            fig = plt.figure(figsize=(8, 4))
            ax1 = fig.add_subplot(1, 2, 1)
            ax1.imshow(fused_orig, cmap='hot')
            ax1.set_title('fused_orig')
            ax1.axis('off')
            ax2 = fig.add_subplot(1, 2, 2)
            ax2.imshow(fused_occ, cmap='hot')
            ax2.set_title('fused_occ')
            ax2.axis('off')
            hm_path = os.path.join(output_dir, f"{base}_fused_compare.png")
            fig.tight_layout()
            fig.savefig(hm_path, dpi=150)
            plt.close(fig)
        except Exception as e:
            hm_path = ''
            print('Failed saving fused compare PNG for', fname, e)

        # create overlays via repository utility (saves combined and overlay images)
        overlay_orig = overlay_occ = ''
        try:
            out_orig = process_and_save_image(model, img_path, output_dir, base_name=base + '_orig', size=size, device=device, use_neck=use_neck, skip_npz=True, overlay=overlay)
            out_occ = process_and_save_image(model, occ_path, output_dir, base_name=base + '_occ', size=size, device=device, use_neck=use_neck, skip_npz=True, overlay=overlay)
            overlay_orig = out_orig[2] or ''
            overlay_occ = out_occ[2] or ''
        except Exception as e:
            print('Overlay generation failed for', fname, e)

        # compute robust metrics (ReLU + sums)
        loc, drop = compute_metrics(fused_orig, fused_occ, mask_bin)

        rows.append({
            'image_id': img_id,
            'file_name': fname,
            'orig_path': img_path,
            'occ_path': occ_path,
            'npz_orig': npz_orig,
            'npz_occ': npz_occ,
            'fused_compare_png': hm_path,
            'overlay_orig': overlay_orig,
            'overlay_occ': overlay_occ,
            'loc_ratio_recomp': loc,
            'occlusion_drop_recomp': drop,
        })

        processed += 1

    # write CSV
    csv_path = os.path.join(output_dir, 'occlusion_results_recomputed.csv')
    fieldnames = list(rows[0].keys()) if rows else ['image_id']
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # produce boxplots
    locs = [r['loc_ratio_recomp'] for r in rows if r['loc_ratio_recomp'] == r['loc_ratio_recomp']]
    drops = [r['occlusion_drop_recomp'] for r in rows if r['occlusion_drop_recomp'] == r['occlusion_drop_recomp']]
    if locs or drops:
        plt.figure(figsize=(8, 4))
        plt.subplot(1, 2, 1)
        plt.boxplot(locs)
        plt.title('loc_ratio_recomp (ReLU sum)')
        plt.ylabel('localization ratio')
        plt.subplot(1, 2, 2)
        plt.boxplot(drops)
        plt.title('occlusion_drop_recomp (ReLU sum)')
        plt.ylabel('fraction drop')
        plt.tight_layout()
        plot_path = os.path.join(output_dir, 'occlusion_boxplots.png')
        plt.savefig(plot_path, dpi=150)
        print('Wrote plot to', plot_path)

    print('Wrote recomputed CSV to', csv_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Occlusion sensitivity pipeline (merged + robust metrics)')
    p.add_argument('--image-dir', type=str, default='VMamba/imagedata/try_images_resized/val1')
    p.add_argument('--ann-json', type=str, default='VMamba/imagedata/try_images_resized/val1.json')
    p.add_argument('--weights', type=str, default='VMamba/detection/results/epoch_100.pth')
    p.add_argument('--output-dir', type=str, default='VMamba/analyze/show/occlusion_val1')
    p.add_argument('--size', type=int, default=224)
    p.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--max-images', type=int, default=None)
    p.add_argument('--use-neck', action='store_true', default=True)
    p.add_argument('--no-overlay', dest='overlay', action='store_false')
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    run_analysis(
        image_dir=args.image_dir,
        ann_json=args.ann_json,
        weights=args.weights,
        output_dir=args.output_dir,
        size=args.size,
        device=args.device,
        max_images=args.max_images,
        use_neck=args.use_neck,
        overlay=args.overlay,
    )


if __name__ == '__main__':
    main()
