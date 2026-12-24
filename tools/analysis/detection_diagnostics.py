#!/usr/bin/env python3
"""
Comprehensive detection diagnostics:
- size-wise FP type breakdown
- PR curve and best-F1 threshold search
- save example images for TP / FP types (background / duplicate /localization / class)

Outputs saved to given output prefix.
"""
import argparse
import json
import os
from collections import defaultdict, Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import numpy as np


def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])
    interW = max(0.0, xB - xA)
    interH = max(0.0, yB - yA)
    inter = interW * interH
    boxAA = boxA[2] * boxA[3]
    boxBB = boxB[2] * boxB[3]
    union = boxAA + boxBB - inter
    if union <= 0:
        return 0.0
    return inter / union


def load_coco(gt_json):
    with open(gt_json, 'r') as f:
        coco = json.load(f)
    images = {img['id']: img for img in coco.get('images', [])}
    gts = defaultdict(list)
    for ann in coco.get('annotations', []):
        gts[ann['image_id']].append(ann)
    return images, gts


def load_preds(pred_json):
    with open(pred_json, 'r') as f:
        preds = json.load(f)
    # sort descending by score
    preds.sort(key=lambda x: x.get('score', 0), reverse=True)
    preds_by_image = defaultdict(list)
    for p in preds:
        preds_by_image[p['image_id']].append(p)
    return preds, preds_by_image


def size_bucket(pred, images):
    img = images.get(pred['image_id'])
    if not img:
        return 'unknown'
    area_rel = (pred['bbox'][2] * pred['bbox'][3]) / float(img['width'] * img['height'])
    if area_rel < 0.01:
        return 'small'
    elif area_rel < 0.1:
        return 'medium'
    else:
        return 'large'


def baseline_error_categorize(images, gts, preds_by_image, iou_thr=0.5, iou_loc=0.3):
    counts = Counter()
    size_fp = defaultdict(Counter)
    # copy gt used flags per image
    for img_id, preds in preds_by_image.items():
        gt_list = gts.get(img_id, [])
        used = {gt['id']: False for gt in gt_list}
        for p in preds:
            best_i = 0.0
            best_gt = None
            for gt in gt_list:
                val = iou(p['bbox'], gt['bbox'])
                if val > best_i:
                    best_i = val
                    best_gt = gt
            bsize = size_bucket(p, images)
            if best_i >= iou_thr and best_gt is not None:
                if not used.get(best_gt['id'], False):
                    if best_gt['category_id'] == p.get('category_id'):
                        counts['TP'] += 1
                    else:
                        counts['FP_class'] += 1
                        size_fp[bsize]['FP_class'] += 1
                    used[best_gt['id']] = True
                else:
                    counts['FP_duplicate'] += 1
                    size_fp[bsize]['FP_duplicate'] += 1
            else:
                if best_i >= iou_loc:
                    counts['FP_localization'] += 1
                    size_fp[bsize]['FP_localization'] += 1
                else:
                    counts['FP_background'] += 1
                    size_fp[bsize]['FP_background'] += 1
    return counts, size_fp


def pr_curve_and_best_f1(images, gts, preds, iou_thr=0.5):
    # Evaluate at thresholds; preds are globally sorted by score desc
    scores = sorted({0.0} | {p.get('score', 0.0) for p in preds})
    scores = sorted(scores)
    pr = []
    best = {'f1': 0, 'thr': None, 'prec': 0, 'rec': 0}
    # To speed, sample 200 thresholds uniformly from score range
    thrs = np.linspace(min(scores), max(scores), num=200)
    for thr in thrs:
        # consider preds with score >= thr
        selected = [p for p in preds if p.get('score', 0) >= thr]
        # build preds_by_image for this threshold
        sel_by_img = defaultdict(list)
        for p in selected:
            sel_by_img[p['image_id']].append(p)
        # match per image greedily (selected preds assumed sorted by score global)
        TP = 0
        FP = 0
        total_gt = sum(len(v) for v in gts.values())
        matched_gt = set()
        for img_id, plist in sel_by_img.items():
            gt_list = gts.get(img_id, [])
            for p in plist:
                best_i = 0.0
                best_gt = None
                for gt in gt_list:
                    if gt['id'] in matched_gt:
                        continue
                    val = iou(p['bbox'], gt['bbox'])
                    if val > best_i:
                        best_i = val
                        best_gt = gt
                if best_i >= iou_thr and best_gt is not None and best_gt['category_id'] == p.get('category_id'):
                    TP += 1
                    matched_gt.add(best_gt['id'])
                else:
                    FP += 1
        prec = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        rec = TP / total_gt if total_gt > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        pr.append((thr, prec, rec, f1))
        if f1 > best['f1']:
            best.update({'f1': f1, 'thr': thr, 'prec': prec, 'rec': rec})
    return pr, best


def save_pr_plot(pr, out_prefix, best=None):
    th, prec, rec, f1 = zip(*pr)
    fig, ax = plt.subplots(figsize=(6,5))
    ax.plot(rec, prec, label='PR')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    title = 'Precision-Recall curve'
    if best is not None:
        title += f"  |  best F1={best.get('f1'):.3f}, thr={best.get('thr'):.3f}, P={best.get('prec'):.3f}, R={best.get('rec'):.3f}"
        # also annotate with text box
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        ax.text(0.98, 0.02, f"best F1={best.get('f1'):.3f}\nthr={best.get('thr'):.3f}\nP={best.get('prec'):.3f}\nR={best.get('rec'):.3f}",
                transform=ax.transAxes, fontsize=9, verticalalignment='bottom', horizontalalignment='right', bbox=props)
    ax.set_title(title)
    ax.grid(True)
    out = out_prefix + '_pr.png'
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def collect_bbox_sizes(images, gts, out_prefix, bins=128):
    # collect normalized widths and heights from GT
    widths = []
    heights = []
    for img_id, anns in gts.items():
        img = images.get(img_id)
        if img is None:
            continue
        iw = img.get('width', 0) or 0
        ih = img.get('height', 0) or 0
        for ann in anns:
            bx, by, bw, bh = ann.get('bbox', [0,0,0,0])
            if iw > 0 and ih > 0 and bw > 0 and bh > 0:
                widths.append(bw / float(iw))
                heights.append(bh / float(ih))
    if len(widths) == 0:
        return None, None
    H, xedges, yedges = np.histogram2d(widths, heights, bins=bins, range=[[0,1],[0,1]])
    H_norm = H / H.sum()

    # plot linear heatmap
    fig, ax = plt.subplots(figsize=(6,5))
    im = ax.imshow(H_norm.T, origin='lower', extent=[0,1,0,1], aspect='auto', cmap='viridis')
    ax.set_xlabel('bbox width (rel)')
    ax.set_ylabel('bbox height (rel)')
    ax.set_title('GT bbox width x height distribution')
    fig.colorbar(im, ax=ax, label='density')
    out_linear = out_prefix + '_bbox_heatmap.png'
    fig.tight_layout()
    fig.savefig(out_linear, dpi=150)
    plt.close(fig)

    # plot log-scaled heatmap
    H_log = np.log1p(H)
    fig, ax = plt.subplots(figsize=(6,5))
    im = ax.imshow(H_log.T, origin='lower', extent=[0,1,0,1], aspect='auto', cmap='magma')
    ax.set_xlabel('bbox width (rel)')
    ax.set_ylabel('bbox height (rel)')
    ax.set_title('GT bbox width x height distribution (log)')
    fig.colorbar(im, ax=ax, label='log(count+1)')
    out_log = out_prefix + '_bbox_heatmap_log.png'
    fig.tight_layout()
    fig.savefig(out_log, dpi=150)
    plt.close(fig)

    # save simple stats
    stats = {
        'num_boxes': int(len(widths)),
        'width_mean': float(np.mean(widths)),
        'height_mean': float(np.mean(heights)),
    }
    with open(out_prefix + '_bbox_stats.json', 'w') as f:
        json.dump(stats, f, indent=2)

    return out_linear, out_log


def plot_counts(counts, out_prefix, best=None):
    labels = ['TP', 'FP_duplicate', 'FP_localization', 'FP_class', 'FP_background']
    vals = [counts.get(l, 0) for l in labels]
    fig, ax = plt.subplots(figsize=(9,5))
    bars = ax.bar(labels, vals, color=['#2ca02c','#ff7f0e','#d62728','#9467bd','#8c564b'])
    ax.set_ylabel('count')
    ax.set_title('Detection error breakdown')
    for b,v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + max(vals)*0.01, str(int(v)), ha='center', va='bottom')

    # annotate best info if provided (top-right)
    if best is not None:
        text = f"best F1={best.get('f1'):.3f}\nthr={best.get('thr'):.3f}\nP={best.get('prec'):.3f}\nR={best.get('rec'):.3f}"
        props = dict(boxstyle='round', facecolor='white', alpha=0.6)
        ax.text(0.98, 0.95, text, transform=ax.transAxes, fontsize=9, verticalalignment='top', horizontalalignment='right', bbox=props)

    out_png = out_prefix + '_error_breakdown.png'
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def save_examples(images_meta, preds_by_image, gts, preds, out_prefix, iou_thr=0.5):
    # collect FP examples by type
    examples = defaultdict(list)
    for img_id, plist in preds_by_image.items():
        gt_list = gts.get(img_id, [])
        used = set()
        for p in plist:
            best_i = 0.0
            best_gt = None
            for gt in gt_list:
                val = iou(p['bbox'], gt['bbox'])
                if val > best_i:
                    best_i = val
                    best_gt = gt
            if best_i >= iou_thr and best_gt is not None and best_gt['id'] not in used:
                if best_gt['category_id'] == p.get('category_id'):
                    # TP
                    if len(examples['TP']) < 5:
                        examples['TP'].append((img_id, p, None))
                else:
                    if len(examples['FP_class']) < 5:
                        examples['FP_class'].append((img_id, p, best_gt))
                used.add(best_gt['id'])
            else:
                if best_i >= 0.3:
                    if len(examples['FP_localization']) < 5:
                        examples['FP_localization'].append((img_id, p, best_gt))
                else:
                    if len(examples['FP_background']) < 5:
                        examples['FP_background'].append((img_id, p, best_gt))
    # duplicates: find preds that overlap the same gt after sorting
    # simple heuristic: if two preds for same gt with IoU>=iou_thr
    for img_id, plist in preds_by_image.items():
        for i in range(len(plist)):
            for j in range(i+1, len(plist)):
                p1 = plist[i]; p2 = plist[j]
                for gt in gts.get(img_id, []):
                    if iou(p1['bbox'], gt['bbox']) >= iou_thr and iou(p2['bbox'], gt['bbox']) >= iou_thr:
                        if len(examples['FP_duplicate']) < 5:
                            examples['FP_duplicate'].append((img_id, p2, gt))
    # save example images
    os.makedirs(out_prefix + '_examples', exist_ok=True)
    for etype, items in examples.items():
        for idx, (img_id, pred, gt) in enumerate(items):
            meta = images_meta.get(img_id)
            if meta is None:
                continue
            img_path = meta.get('file_name')
            # try absolute path in same folder as GT images
            # if path not absolute, assume images located relative to GT json folder
            if not os.path.isabs(img_path):
                # look for image under VMamba imagedata
                candidate = os.path.join('/home/wxb/mamba-main/VMamba/imagedata/newdata/test', img_path)
                if os.path.exists(candidate):
                    img_path = candidate
            if not os.path.exists(img_path):
                continue
            im = Image.open(img_path).convert('RGB')
            draw = ImageDraw.Draw(im)
            # draw pred box (red)
            x,y,w,h = pred['bbox']
            draw.rectangle([x,y,x+w,y+h], outline='red', width=3)
            draw.text((x, max(0,y-10)), f"s={pred.get('score',0):.2f}", fill='red')
            if gt is not None:
                gx,gy,gw,gh = gt['bbox']
                draw.rectangle([gx,gy,gx+gw,gy+gh], outline='lime', width=2)
            outimg = os.path.join(out_prefix + '_examples', f"{etype}_{idx}_{img_id}.jpg")
            im.save(outimg)
    return out_prefix + '_examples'


def annotate_predictions(images, gts, preds, preds_by_image, iou_thr=0.5, iou_loc=0.3):
    # preds is a list sorted by score desc
    labeled = []
    # track used GT ids per image to identify duplicates
    used_per_image = {img_id: set() for img_id in gts.keys()}
    for p in preds:
        img_id = p['image_id']
        gt_list = gts.get(img_id, [])
        best_i = 0.0
        best_gt = None
        for gt in gt_list:
            val = iou(p['bbox'], gt['bbox'])
            if val > best_i:
                best_i = val
                best_gt = gt
        etype = 'FP_background'
        if best_i >= iou_thr and best_gt is not None:
            if best_gt.get('id') not in used_per_image.get(img_id, set()):
                if best_gt.get('category_id') == p.get('category_id'):
                    etype = 'TP'
                    used_per_image.setdefault(img_id, set()).add(best_gt.get('id'))
                else:
                    etype = 'FP_class'
                    used_per_image.setdefault(img_id, set()).add(best_gt.get('id'))
            else:
                etype = 'FP_duplicate'
        else:
            if best_i >= iou_loc:
                etype = 'FP_localization'
            else:
                etype = 'FP_background'
        p_l = dict(p)
        p_l['error_type'] = etype
        p_l['best_iou_with_gt'] = float(best_i)
        if best_gt is not None:
            p_l['best_gt_id'] = best_gt.get('id')
            p_l['best_gt_cat'] = best_gt.get('category_id')
        labeled.append(p_l)
    return labeled


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt', required=True)
    parser.add_argument('--pred', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    images, gts = load_coco(args.gt)
    preds, preds_by_image = load_preds(args.pred)

    counts, size_fp = baseline_error_categorize(images, gts, preds_by_image)
    with open(args.out + '_counts.json', 'w') as f:
        json.dump({'counts': dict(counts), 'size_fp': {k: dict(v) for k,v in size_fp.items()}}, f, indent=2)

    # generate bbox size heatmaps from GT
    heat_linear, heat_log = collect_bbox_sizes(images, gts, args.out)
    if heat_linear is not None:
        print('Saved bbox heatmaps:', heat_linear, heat_log)

    # compute PR curve and best F1 first (so we can annotate plots)
    pr, best = pr_curve_and_best_f1(images, gts, preds, iou_thr=0.5)
    with open(args.out + '_pr_best.json', 'w') as f:
        json.dump({'best': best}, f, indent=2)
    pr_png = save_pr_plot(pr, args.out, best)

    # annotate predictions with error_type and save
    preds_labeled = annotate_predictions(images, gts, preds, preds_by_image, iou_thr=0.5, iou_loc=0.3)
    with open(args.out + '_preds_labeled.json', 'w') as f:
        json.dump(preds_labeled, f, indent=2)
    print('Saved labeled predictions:', args.out + '_preds_labeled.json')

    # generate bar chart (best info shown on plot)
    out_bar = plot_counts(dict(counts), args.out, best)

    ex_dir = save_examples(images, preds_by_image, gts, preds, args.out)

    print('Saved counts:', args.out + '_counts.json')
    print('Saved PR plot:', pr_png)
    print('Saved best:', args.out + '_pr_best.json')
    print('Saved examples dir:', ex_dir)
    print('Saved bar chart:', out_bar)


if __name__ == '__main__':
    main()
