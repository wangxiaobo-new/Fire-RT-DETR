import os
import sys
import traceback
import torch

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
# Ensure DEIM-main/engine is importable like when running train.py
sys.path.insert(0, os.path.join(root, 'DEIM-main'))
sys.path.insert(0, root)

from engine.core import YAMLConfig, yaml_utils
from engine.misc import dist_utils
from engine.solver import TASKS


def main():
    cfg_path = 'DEIM-main/configs/deim_rtdetrv2/deim_r50vd_60e_mamba_dfine_coco.yml'
    print('Loading config:', cfg_path)
    cfg = YAMLConfig(cfg_path)

    # minimal distributed setup (single-process)
    dist_utils.setup_distributed(0, 'builtin', seed=0)

    print('Building solver...')
    solver = TASKS[cfg.yaml_cfg['task']](cfg)
    # prepare solver (sets up model, criterion, dataloaders)
    solver.train()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = solver.model.to(device)
    criterion = solver.criterion.to(device)

    dl = solver.train_dataloader
    it = iter(dl)
    samples, targets = next(it)
    samples = samples.to(device)
    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

    print('Got one batch: samples device', samples.device)

    try:
        torch.autograd.set_detect_anomaly(True)
        print('Running forward...')
        outputs = model(samples, targets=targets)

        def print_finite(name, x):
            try:
                print(f"{name}: finite={torch.isfinite(x).all().item()}, any_nan={torch.isnan(x).any().item()}, any_inf={torch.isinf(x).any().item()}, shape={tuple(x.shape)}")
            except Exception:
                print(f"{name}: cannot evaluate (non-tensor)")

        # Inspect common tensors
        if 'pred_boxes' in outputs:
            print_finite('pred_boxes', outputs['pred_boxes'])
        if 'pred_logits' in outputs:
            print_finite('pred_logits', outputs['pred_logits'])
        if 'ref_points' in outputs:
            print_finite('ref_points', outputs['ref_points'])
        if 'raw_bbox_logits' in outputs:
            print_finite('raw_bbox_logits', outputs['raw_bbox_logits'])
        if 'aux_outputs' in outputs:
            try:
                print('aux_outputs len:', len(outputs['aux_outputs']))
            except Exception:
                pass

        print('Computing loss and backward to trigger anomaly detection...')
        metas = dict(epoch=0, step=0, global_step=0, epoch_step=1)
        loss_dict = criterion(outputs, targets, **metas)
        loss = sum(loss_dict.values())
        print('Loss computed:', loss.item())
        loss.backward()

    except Exception as e:
        print('Exception during forward/backward:')
        traceback.print_exc()
        # try to dump suspicious tensors
        try:
            torch.save({'outputs': {k: (v.detach().cpu() if torch.is_tensor(v) else None) for k, v in outputs.items()}}, './NaN_debug_outputs.pth')
            print('Saved debug outputs to ./NaN_debug_outputs.pth')
        except Exception:
            pass


if __name__ == '__main__':
    main()
