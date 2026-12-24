#!/usr/bin/env python3
import os
import sys
import argparse
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
# Ensure DEIM-main package is importable (engine package lives under DEIM-main)
sys.path.insert(0, os.path.join(ROOT, 'DEIM-main'))
sys.path.insert(0, ROOT)

from engine.core import YAMLConfig, yaml_utils
from engine.solver import TASKS
from engine.misc import dist_utils


def contains_nan(obj):
    if torch.is_tensor(obj):
        return torch.isnan(obj).any().item() or torch.isinf(obj).any().item()
    if isinstance(obj, (list, tuple)):
        return any(contains_nan(x) for x in obj)
    if isinstance(obj, dict):
        return any(contains_nan(x) for x in obj.values())
    return False


def save_debug(name, obj):
    path = f"/tmp/nan_debug_{name}.pt"
    try:
        torch.save(obj, path)
        print(f"Saved debug to {path}")
    except Exception as e:
        print(f"Failed saving {name}: {e}")


def register_hooks(module):
    hooks = []

    def make_hook(name):
        def hook(mod, inp, out):
            if contains_nan(out) or contains_nan(inp):
                print(f"NaN detected in module: {name}")
                save_debug(f"module_{name}_input", inp)
                save_debug(f"module_{name}_output", out)
                # Also try to save module state
                try:
                    save_debug(f"module_{name}_state", {k: v.cpu() for k, v in mod.state_dict().items()})
                except Exception:
                    pass
                raise RuntimeError(f"NaN detected in module: {name}")
        return hook

    for name, mod in module.named_modules():
        # skip container root to avoid too noisy
        if len(list(mod.children())) == 0:
            h = mod.register_forward_hook(make_hook(name or 'root'))
            hooks.append((name, h))
    return hooks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', default='/home/wxb/mamba-main/DEIM-main/configs/deim_rtdetrv2/deim_r50vd_dfinedecaode_HF3_2+mamencode.yml')
    parser.add_argument('-r', '--resume', default='/home/wxb/mamba-main/outputs/rtdetr_dfinedecode_DCTCA1.0+mambaencode/checkpoint0074.pth')
    parser.add_argument('--scope', default='all', choices=['all','decoder','heads','encoder','backbone'])
    parser.add_argument('--batch-size', type=int, default=None, help='Override train dataloader batch size')
    args = parser.parse_args()

    update_dict = {}
    cfg = YAMLConfig(args.config, **update_dict)

    solver = TASKS[cfg.yaml_cfg['task']](cfg)
    # prepare training components
    solver.train()

    model = solver.model
    device = solver.device

    print('Registering hooks...')
    hooks = register_hooks(model)
    # filter hooks by scope
    scope = getattr(args, 'scope', 'all')
    if scope != 'all':
        scope = scope.lower()
        def match(name):
            if scope == 'decoder':
                return 'decoder' in name
            if scope == 'heads':
                return any(k in name for k in ['head', 'score', 'bbox', 'corner', 'pred'])
            if scope == 'encoder':
                return 'encoder' in name
            if scope == 'backbone':
                return any(k in name for k in ['backbone', 'res', 'stem'])
            return True

        hooks = [h for (n, h) in hooks if match(n)]


    # possibly override batch size to reduce memory
    if args.batch_size is not None:
        try:
            solver.train_dataloader.batch_size = args.batch_size
            # if sampler exists, update batch_size where applicable
        except Exception:
            pass

    # Run single batch
    dl = solver.train_dataloader
    it = iter(dl)
    try:
        samples, targets = next(it)
    except StopIteration:
        print('Train dataloader empty')
        return

    samples = samples.to(device)
    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

    try:
        with torch.no_grad():
            outputs = model(samples, targets=targets)
        print('Forward done, no NaN detected by hooks in forward outputs')
    except Exception as e:
        print('Exception during forward:', repr(e))
    finally:
        for h in hooks:
            h.remove()


if __name__ == '__main__':
    main()
