"""Single-process paper_v2 runs. No data or raw logs are uploaded.

Run from DEIM-main: python validation_run.py v2_base_seed0 [--run]
Only --run launches training. Use a fresh checkout with dependencies installed.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan(name):
    match = re.fullmatch(r'v2_[a-z0-9_]+_seed(\d+)', name)
    if not match:
        raise ValueError('Expected a paper_v2 config stem ending in _seedN')
    seed = int(match[1])
    path = Path('configs/paper_v2') / (name + '.yml')
    cfg = yaml.safe_load((ROOT / path).read_text(encoding='utf8'))
    if cfg.get('seed', seed) != seed or not isinstance(cfg['use_amp'], bool):
        raise ValueError('Seed mismatch or invalid AMP setting')
    if cfg.get('__include__') or cfg['evaluator']['iou_types'] != ['bbox']:
        raise ValueError('Only standalone bbox configs supported')
    for split in ('train', 'val'):
        ds = cfg[split + '_dataloader']['dataset']
        folder = Path('data/clean_split_v2') / split
        if (Path(ds['img_folder']) != folder or
                Path(ds['ann_file']) != folder / 'annotations_for_training.json'):
            raise ValueError('Unexpected split paths: ' + split)
    args = ['train.py', '-c', path.as_posix(), '--seed', str(seed)]
    if cfg['use_amp']:
        args.append('--use-amp')
    return cfg, args


def summarize(lines, epochs):
    best = None
    count = 0
    for line in lines:
        row = json.loads(line)
        epoch = row['epoch']
        if type(epoch) is not int or epoch != count:
            raise ValueError('Missing, appended or out-of-order epoch')
        values = row['test_coco_eval_bbox']  # det_solver logs val_dataloader with test_ prefix
        if not isinstance(values, list) or len(values) < 12:
            raise ValueError('Expected COCO bbox stats')
        metrics = dict(zip(('AP', 'AP50', 'AP75', 'AR100'), (values[0], values[1], values[2], values[8])))
        if any(type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 1 for v in metrics.values()):
            raise ValueError('Invalid COCO metric; expected fractions')
        if best is None or metrics['AP'] > best['AP']:
            best = dict(epoch=epoch, **metrics)
        count += 1
    if not best or count != epochs:
        raise ValueError(f'Expected {epochs} validation rows, got {count}')
    return best


def run(name, cfg, args):
    if git('status', '--porcelain', '--untracked-files=normal'):
        raise ValueError('Commit code or move untracked files outside the checkout first')
    sha = git('rev-parse', 'HEAD')
    annotations = [ROOT / cfg[s + '_dataloader']['dataset']['ann_file'] for s in ('train', 'val')]
    hashes = [digest(p) for p in annotations]
    if hashes[0] == hashes[1] or annotations[0].samefile(annotations[1]):
        raise ValueError('Identical train and validation annotations')
    record = {'commit': sha, 'config': name, 'config_sha256': digest(ROOT / args[2]),
              'split': 'val', 'annotation_sha256': dict(zip(('train', 'val'), hashes)),
              'eval_hw': cfg['eval_spatial_size'], 'epochs': cfg['epoches'],
              'seed': int(args[4]), 'amp_requested': cfg['use_amp'], 'python': sys.version.split()[0],
              'versions': {k: importlib.metadata.version(k) for k in ('torch', 'torchvision', 'faster-coco-eval')}}
    tag = name + '-' + sha[:12]
    out = Path('outputs/validation') / tag
    report = ROOT.parent / 'results' / (tag + '.json')
    if report.exists():
        raise FileExistsError(report)
    # Catch import errors before reserving the run directory.
    subprocess.run([sys.executable, 'train.py', '--help'], cwd=ROOT,
                   stdout=subprocess.DEVNULL, check=True)
    (ROOT / out).mkdir(parents=True, exist_ok=False)
    args = args + ['--output-dir', out.as_posix()]
    record['argv'] = args
    (ROOT / out / 'manifest.json').write_text(json.dumps(record, indent=2), encoding='utf8')
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)
    if (sha != git('rev-parse', 'HEAD') or git('status', '--porcelain', '--untracked-files=no')
            or hashes != [digest(p) for p in annotations]):
        raise ValueError('Code or annotations changed during training; inspect locally')
    log = ROOT / out / 'log.txt'
    with log.open(encoding='utf8') as rows:
        record['best_val_by_AP'] = summarize(rows, cfg['epoches'])
    record['log_sha256'] = digest(log)
    report.parent.mkdir(exist_ok=True)
    with report.open('x', encoding='utf8') as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write('\n')
    print('Review before staging:', report.name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--run', action='store_true', help='Start a fresh single-process run')
    opt = parser.parse_args()
    cfg, args = plan(opt.name)
    if opt.run:
        run(opt.name, cfg, args)
    else:
        print('Preview only (run adds a unique output directory): python', *args)
        print('Evaluation H,W:', cfg['eval_spatial_size'], 'epochs:', cfg['epoches'])
