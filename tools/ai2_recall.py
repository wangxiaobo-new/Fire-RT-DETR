"""AI2: one frozen postprocessor, no training, clean_split_v2 validation only."""
import hashlib
import json
import math
import sys
from collections import defaultdict
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    area = max(0, min(x+w, u+s)-max(x, u))*max(0, min(y+h, v+t)-max(y, v))
    union = w*h+s*t-area
    return area/union if union > 0 else 0


def rerank(pred):
    # Single pass over original ranking. At most one supporting vote per leader.
    groups = defaultdict(list)
    for p in pred:
        groups[p['image_id'], p['category_id']].append(p)
    for group in groups.values():
        leaders = []
        for rank, p in enumerate(sorted(group, key=lambda q: -q['score'])):
            s = p['score']
            if rank >= 100:
                yield p
                continue
            overlap, idx = max(((iou(p['bbox'], q['bbox']), j) for j, (q, _) in enumerate(leaders)), default=(0, -1))
            if overlap >= .75:
                q, vote = leaders[idx]
                leaders[idx] = q, max(vote, s*overlap)
                yield dict(p, score=s*(1-overlap))
            else:
                leaders.append((p, 0))
        for q, vote in leaders:
            s = q['score']
            yield dict(q, score=s+(1-s)*vote)


def measure(gt, pred, cap=None):
    used = set()
    tp = fp = neg = 0
    n = sum(map(len, gt.values()))
    def point(thr):
        return dict(tp=tp, fp=fp, fn=n-tp, negative_fp=neg, threshold=thr)
    fixed = best = point(None)
    for score, tied in groupby(sorted(pred, key=lambda p: -p['score']), key=lambda p: p['score']):
        for p in tied:
            key = p['image_id']
            ov, j = max(((iou(p['bbox'], g['bbox']), -j) for j, g in enumerate(gt[key])
                         if (key, j) not in used and g['category_id'] == p['category_id']), default=(0, 0))
            if ov >= .5:
                used.add((key, -j))
                tp += 1
            else:
                fp += 1
                neg += int(not gt[key])
        if score >= .73:
            fixed = point(.73)
        if cap is not None and fp <= cap and tp > best['tp']:
            best = point(score)
        if score < .73 and (cap is None or fp > cap):
            break
    return fixed, best


def compare(gt, pred):
    raw = measure(gt, pred)[0]
    cap = raw['fp']
    base = measure(gt, pred, cap)[1]
    fixed, new = measure(gt, rerank(pred), cap)
    return dict(raw_073=raw, revised_073=fixed, raw_budget=base, revised_budget=new,
                delta_tp=new['tp']-base['tp'], delta_negative_fp=new['negative_fp']-base['negative_fp'])


def evaluate(run, ann, predictions):
    ref = json.loads((ROOT/'experiments'/'runs'/run/'eval_val.json').read_bytes())
    if ref['split'] != 'val' or hashlib.sha256(ann).hexdigest() != ref['dataset']['ann_sha256']:
        raise ValueError('Expected archived validation annotations')
    data = json.loads(ann)
    gt = {i['id']: [] for i in data['images']}
    for g in data['annotations']:
        gt[g['image_id']].append(g)
    pred = json.loads(predictions)
    counts = dict.fromkeys(gt, 0)
    cats = {c['id'] for c in data['categories']}
    for p in pred:
        counts[p['image_id']] += 1
        box = p['bbox']
        if (p['category_id'] not in cats or not 0 <= p['score'] <= 1 or len(box) != 4
                or not all(map(math.isfinite, box)) or min(box[2:]) < 0):
            raise ValueError('Invalid detection')
    if set(counts.values()) != {300}:
        raise ValueError('Expected 300 unfiltered predictions per validation image')
    check = measure({i: g for i, g in gt.items() if g}, [p for p in pred if gt[p['image_id']]])[0]
    # all-images-v2: prf_at_conf now includes negative-image FP; our `check` above is
    # positive-image-only, so compare against the archived legacy positive-image counts.
    ref_prf = ref.get('prf_legacy_before_all_images_fix', {}).get('prf_at_conf', ref['prf_at_conf'])
    if any(check[k] != ref_prf[k] for k in ('tp', 'fp', 'fn')):
        raise ValueError('Historical positive-image counts differ; verify source first')
    return dict(run=run, prediction_sha256=hashlib.sha256(predictions).hexdigest(), **compare(gt, pred))


if __name__ == '__main__':
    if len(sys.argv) != 4 or sys.argv[1] not in ('0', '1', '2'):
        sys.exit('Usage: python tools/ai2_recall.py SEED VAL_ANNOTATIONS RAW_VAL_PREDICTIONS')
    seed = sys.argv[1]
    run = 'v2_dcca_r03_seed'+seed+('_retry' if seed == '0' else '')
    print(json.dumps(evaluate(run, Path(sys.argv[2]).read_bytes(), Path(sys.argv[3]).read_bytes()), indent=2))
