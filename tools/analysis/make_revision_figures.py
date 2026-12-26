#!/usr/bin/env python3
"""Generate revision figures for B6 (FP examples) and B7 (bbox size distribution)."""
from __future__ import annotations
import json, math, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / 'VMamba/imagedata/clean_split_v2'
OUT = ROOT / 'revision/figures'
OUT.mkdir(parents=True, exist_ok=True)


def _peak_bin(h):
    i, j = np.unravel_index(np.argmax(h[0]), h[0].shape)
    return {'log10_w': float((h[1][i] + h[1][i+1]) / 2), 'log10_h': float((h[2][j] + h[2][j+1]) / 2)}


def plot_bbox_distribution():
    # Use original (non-augmented) images across clean_split_v2 splits to avoid duplicate aug copies.
    ws_rel, hs_rel, areas, splits = [], [], [], []
    for sp in ['train','val','test']:
        d = json.loads((SPLIT/sp/'annotations_for_training.json').read_text())
        imgs = {im['id']: im for im in d['images']}
        for a in d['annotations']:
            im = imgs[a['image_id']]
            fn = os.path.basename(im['file_name'])
            if '_aug_' in fn: continue
            W, H = im.get('width',512), im.get('height',512)
            x,y,w,h = a['bbox']
            ws_rel.append(w/W); hs_rel.append(h/H); areas.append(w*h); splits.append(sp)
    ws_rel=np.array(ws_rel); hs_rel=np.array(hs_rel); areas=np.array(areas)
    fig, axes = plt.subplots(1,2, figsize=(12,5))
    # left: relative log10 width/height heatmap (paper fig7 convention)
    x = np.log10(ws_rel); y = np.log10(hs_rel)
    h = axes[0].hist2d(x, y, bins=50, range=[[-2.2, 0.1],[-2.2, 0.1]], cmap='magma')
    axes[0].set_xlabel('log10(width / image width)')
    axes[0].set_ylabel('log10(height / image height)')
    axes[0].set_title('Clean split v2 original boxes: relative size distribution')
    plt.colorbar(h[3], ax=axes[0], label='count')
    # right: absolute pixel area histogram with COCO thresholds
    axes[1].hist(areas, bins=40, color='steelblue', alpha=0.85)
    for t, name in [(32*32,'COCO small=1024 px^2'),(96*96,'COCO medium=9216 px^2')]:
        axes[1].axvline(t, color='red', linestyle='--', linewidth=1.2)
        axes[1].text(t*1.05, axes[1].get_ylim()[1]*0.85 if axes[1].get_ylim()[1]>0 else 1, name, rotation=90, color='red', fontsize=8)
    axes[1].set_xlabel('bbox area (px^2) at 512x512')
    axes[1].set_ylabel('count')
    axes[1].set_title('Absolute area distribution (COCO size buckets)')
    fig.tight_layout()
    p = OUT/'bbox_distribution_clean_split_v2.png'
    fig.savefig(p, dpi=160); plt.close(fig)
    stats = {
        'n_boxes': int(len(areas)),
        'abs_area_px2': {'mean': float(areas.mean()), 'median': float(np.median(areas)),
                         'p10': float(np.percentile(areas,10)), 'p25': float(np.percentile(areas,25)),
                         'p75': float(np.percentile(areas,75)), 'p90': float(np.percentile(areas,90)),
                         'min': float(areas.min()), 'max': float(areas.max())},
        'relative_area': {'mean': float((ws_rel*hs_rel).mean()), 'median': float(np.median(ws_rel*hs_rel))},
        'coco_buckets': {'small(<1024)': int((areas<1024).sum()), 'medium(1024..9216)': int(((areas>=1024)&(areas<9216)).sum()), 'large(>=9216)': int((areas>=9216).sum())},
        'peak_2d_bin_center': _peak_bin(h),
        'figure': str(p.relative_to(ROOT)),
    }
    (ROOT/'revision/bbox_distribution_clean_split_v2.json').write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats,indent=2))

def contact_sheet(items, out_path, cols=4, size=220, title_fn=None):
    n=len(items); rows=(n+cols-1)//cols
    canvas=Image.new('RGB',(cols*size, rows*(size+22)),(255,255,255))
    draw=ImageDraw.Draw(canvas)
    for idx,it in enumerate(items):
        r,c=divmod(idx,cols)
        try:
            im=Image.open(it['path']).convert('RGB').resize((size,size),Image.LANCZOS)
        except Exception:
            continue
        canvas.paste(im,(c*size,r*(size+22)+22))
        for b in it.get('boxes',[]):
            x,y,w,h=b
            # boxes are in original 512 coordinate; scale to thumb
            sx=im.width/512; sy=im.height/512
            draw.rectangle([c*size+x*sx, r*(size+22)+22+y*sy, c*size+(x+w)*sx, r*(size+22)+22+(y+h)*sy], outline=(255,0,0), width=2)
        label=title_fn(it) if title_fn else it.get('label','')
        draw.text((c*size+3,r*(size+22)+4), label[:42], fill=(0,0,0))
    canvas.save(out_path)
    print('saved',out_path)

def plot_fp_examples(run_id):
    summ=json.loads((ROOT/'revision/clean_test_summary.json').read_text())
    if 'runs' not in summ or run_id not in summ['runs']:
        print('run not in clean_test_summary:',run_id); return
    ex=summ['runs'][run_id]['error_breakdown']['top_fp_examples']
    items=[]
    for e in ex[:12]:
        items.append({'path': SPLIT/'test'/e['file_name'], 'boxes':[e['bbox_xywh']],
                      'label': f"{e['error_type'].replace('FP_','')} s={e['score']:.2f} iou={e['best_iou_with_gt']:.2f}"})
    if items:
        contact_sheet(items, OUT/f'fp_examples_{run_id}.png', cols=3)
    # negative images
    neg=summ['gt_stats']['negative_images']
    ni=[{'path': SPLIT/'test'/x['file_name'], 'boxes':[], 'label': x['file_name']} for x in neg]
    contact_sheet(ni, OUT/'negative_test_images.png', cols=3)

if __name__=='__main__':
    plot_bbox_distribution()
    for rid in ['v2_full_seed0','v2_dcca_r03_seed2']:
        plot_fp_examples(rid)
