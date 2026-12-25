#!/usr/bin/env python3
"""Backfill PRF/best-F1 in existing eval_*.json under all-images-v2.

Fixes the old bug where `prf_at_threshold` only looped over images present in
annotations (negative images with 0 GT were skipped, so their FPs were omitted).
Uses saved pred_{split}.json; no model inference, no test access, COCO metrics untouched.
Updates revision/paper_v2_results.csv P/R/F1 columns from updated eval_test.json.
"""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from eval_unified import prf_at_threshold, best_f1_over_grid


def load_gt_all(ann_path):
    data = json.loads(Path(ann_path).read_text(encoding='utf-8'))
    gt = {int(im['id']): [] for im in data['images']}
    for a in data.get('annotations', []):
        gt[int(a['image_id'])].append(a)
    return gt


def main():
    changed = []
    for ev_path in sorted((ROOT / 'experiments' / 'runs').glob('v2_*/eval_*.json')):
        run_dir = ev_path.parent
        rid = run_dir.name
        d = json.loads(ev_path.read_text(encoding='utf-8'))
        split = d.get('split')
        if split not in ('val', 'test'):
            continue
        if d.get('prf_version') == 'all-images-v2':
            continue
        pred_path = run_dir / f'pred_{split}.json'
        if not pred_path.exists():
            print('skip (no predictions)', ev_path)
            continue
        ann_path = d['dataset']['ann_file']
        if not Path(ann_path).exists():
            print('skip (no gt)', ev_path, ann_path)
            continue
        gt = load_gt_all(ann_path)
        preds = json.loads(pred_path.read_text(encoding='utf-8'))
        old_prf = d.get('prf_at_conf', {})
        old_bf = d.get('best_f1', {})
        conf = float(old_prf.get('conf_threshold', 0.73))
        iou = float(old_prf.get('iou_threshold', 0.5))
        new_prf = prf_at_threshold(gt, preds, conf, iou)
        new_bf = best_f1_over_grid(gt, preds, iou)
        d['prf_legacy_before_all_images_fix'] = {
            'prf_at_conf': {k: old_prf.get(k) for k in ('tp', 'fp', 'fn', 'n_selected_preds', 'precision', 'recall', 'f1')},
            'best_f1': {k: old_bf.get(k) for k in ('score_threshold', 'tp', 'fp', 'fn', 'precision', 'recall', 'f1')},
            'note': 'computed by pre-fix eval_unified.py that skipped negative (zero-GT) images in PRF loop; do NOT cite',
        }
        d['prf_version'] = 'all-images-v2'
        d['prf_at_conf'] = {
            'rule': 'all-images-v2: per-image greedy matching over ALL images (including negative images); '
                    'predictions sorted by score desc, best unmatched GT by IoU, match if IoU >= iou_threshold; '
                    'precision=TP/(TP+FP), recall=TP/(TP+FN), F1=2PR/(P+R)',
            'conf_threshold': conf, 'iou_threshold': iou, **new_prf,
        }
        d['best_f1'] = {
            'rule': 'all-images-v2: same greedy matching over ALL images; grid search over conf threshold in [0,1] with 201 points',
            'iou_threshold': iou, **new_bf,
        }
        ev_path.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding='utf-8')
        changed.append((rid, split, old_prf.get('fp'), new_prf.get('fp'), old_bf.get('f1'), new_bf.get('f1')))
    print(f'backfilled {len(changed)} eval files')
    for c in changed[:10]:
        print(' ', c)
    # update CSV P/R/F1 from eval_test
    csv_path = ROOT / 'revision' / 'paper_v2_results.csv'
    if csv_path.exists():
        rows = list(csv.DictReader(csv_path.open(encoding='utf-8')))
        fields = rows[0].keys() if rows else []
        for r in rows:
            p = ROOT / 'experiments' / 'runs' / r['run_id'] / 'eval_test.json'
            if p.exists():
                d = json.loads(p.read_text(encoding='utf-8'))
                pr = d.get('prf_at_conf', {})
                r['test_P'] = pr.get('precision', r.get('test_P', ''))
                r['test_R'] = pr.get('recall', r.get('test_R', ''))
                r['test_F1@conf'] = pr.get('f1', r.get('test_F1@conf', ''))
        with csv_path.open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(fields))
            w.writeheader(); w.writerows(rows)
        print('updated', csv_path)


if __name__ == "__main__":
    main()
