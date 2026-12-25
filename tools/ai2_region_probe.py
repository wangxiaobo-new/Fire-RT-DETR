"""AI2: validation only. Directly reuse eval_unified inference, trusted local EMA only."""
import argparse
import json
import math
from pathlib import Path


def iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    area = max(0, min(x+w, u+s)-max(x, u))*max(0, min(y+h, v+t)-max(y, v))
    return area / max(1e-12, w*h+s*t-area)


def audit(data, predictions, verified=None):
    ids = {im['id'] for im in data['images']}
    gt = {i: {} for i in ids}
    small = set()
    for a in data['annotations']:
        if a.get('iscrowd') or a.get('ignore'):
            raise ValueError('Review ignored/crowd GT before running this single-class probe')
        gt[a['image_id']][a['id']] = a
        if a['bbox'][2]*a['bbox'][3] < 1024:
            small.add(a['id'])
    n = len(data['annotations'])
    empty = {i for i in gt if not gt[i]}
    neg = empty if verified is None else set(verified)
    if not neg <= empty or not n or len(data['categories']) != 1:
        raise ValueError('Check class count and verified negative ids')
    category = data['categories'][0]['id']
    hits, errors = [], []
    for p in sorted(predictions, key=lambda p: -p['score']):
        i, score = p['image_id'], p['score']
        if p['category_id'] != category or not math.isfinite(score):
            raise ValueError('Check class remapping or scores')
        overlap, key = max(((iou(a['bbox'], p['bbox']), k) for k, a in gt[i].items()), default=(0, -1))
        if overlap >= 0.5:
            hits.append((score, key))
            del gt[i][key]
        else:
            errors.append((score, i))

    def at(t):
        matched = [k for s, k in hits if s >= t]
        fp = [i for s, i in errors if s >= t]
        on_neg = [i for i in fp if i in neg]
        return dict(threshold=t, recall=len(matched)/n, tp=len(matched), fp=len(fp), fn=n-len(matched),
                    small_n=len(small), small_recall=len(small.intersection(matched))/len(small) if small else None,
                    negative_n=len(neg), negative_fp=len(on_neg), fppi=len(on_neg)/len(neg) if neg else None,
                    alarm_fraction=len(set(on_neg))/len(neg) if neg else None,
                    matched_ids=matched, fp_by_image={str(i): fp.count(i) for i in set(fp)})
    need = math.ceil(.90*n)
    return dict(verified_subset=verified is not None, fixed=at(.73),
                r90=at(hits[need-1][0]) if len(hits) >= need else None)


def main():
    import torch
    import eval_unified as ev
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config', type=Path)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--verified', type=Path, help='Local JSON list of manually confirmed hard-negative validation IDs')
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    root = ev.REPO_ROOT / 'DEIM-main/data/clean_split_v2/val'
    ann = root / 'annotations_for_training.json'
    data = json.loads(ann.read_text(encoding='utf8'))
    verified = json.loads(args.verified.read_text(encoding='utf8')) if args.verified else None
    device = torch.device(args.device)
    _, model, post, loader = ev.build_model_and_loader(str(args.config), root, ann, device, False)
    state, info = ev.load_checkpoint_state(args.checkpoint, 'ema')
    if info['weights_source'] != 'ema.module':
        raise ValueError('Expected EMA; do not mix sources')
    model.load_state_dict(state, strict=True)
    enc = model.encoder
    if not enc.use_dcca or list(enc.feat_strides) != [8, 16, 32]:
        raise ValueError('Expected C3/C4 DCCA')
    result = dict(split='val', ema=info['checkpoint_sha256'], annotations=ev.sha256_file(ann),
                  config=ev.sha256_file(args.config), mode=enc.ai2_region,
                  verified_sha=ev.sha256_file(args.verified) if args.verified else None, runs={})
    for scale in ([1., .5, 0.] if enc.ai2_region == 'off' else [1.]):
        enc.ai2_scale = scale
        preds, count = ev.generate_predictions(model, post, loader, device, False)
        if count != len(data['images']):
            raise ValueError('Incomplete validation loader')
        report = audit(data, preds, verified)
        result['runs'][str(scale)] = report
        print(scale, {k: v for k, v in report['fixed'].items() if k not in ('matched_ids', 'fp_by_image')})
    baseline = result['runs']['1.0']['fixed']
    for record in result['runs'].values():
        current = record['fixed']
        a, b = (set(r['matched_ids']) for r in (baseline, current))
        old, new = (r['fp_by_image'] for r in (baseline, current))
        record['paired_fixed'] = dict(stable_tp=len(a & b), lost_tp=len(a-b), gained_tp=len(b-a),
            fp_count_delta={i: new.get(i, 0)-old.get(i, 0) for i in old.keys() | new.keys()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf8') as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
