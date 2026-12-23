"""
DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from DETR (https://github.com/facebookresearch/detr/blob/main/engine.py)
Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
"""


import sys
import math
from typing import Iterable

import torch
import torch.amp
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp.grad_scaler import GradScaler

from ..optim import ModelEMA, Warmup
from ..data import CocoEvaluator
from ..misc import MetricLogger, SmoothedValue, dist_utils
from ..misc.freeze_utils import enforce_frozen_eval
import os
import time


def _iter_tensors(obj):
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            yield from _iter_tensors(x)
    elif isinstance(obj, dict):
        for x in obj.values():
            yield from _iter_tensors(x)


def _tensor_stats(t: torch.Tensor):
    td = t.detach()
    if td.numel() == 0:
        return {"shape": tuple(td.shape), "numel": 0}
    tf = td.float()
    return {
        "shape": tuple(td.shape),
        "dtype": str(td.dtype),
        "min": float(tf.min().item()),
        "max": float(tf.max().item()),
        "mean": float(tf.mean().item()),
        "std": float(tf.std().item()) if tf.numel() > 1 else 0.0,
        "nan_any": bool(torch.isnan(td).any().item()),
        "inf_any": bool(torch.isinf(td).any().item()),
    }


def _find_nonfinite_parameters(model: torch.nn.Module, max_items: int = 20):
    bad = []
    for name, p in model.named_parameters():
        if p is None:
            continue
        if torch.isnan(p).any() or torch.isinf(p).any():
            bad.append({"name": name, "stats": _tensor_stats(p)})
            if len(bad) >= max_items:
                break
    return bad


def _find_nonfinite_gradients(model: torch.nn.Module, max_items: int = 20):
    bad = []
    for name, p in model.named_parameters():
        if p is None or p.grad is None:
            continue
        g = p.grad
        if torch.isnan(g).any() or torch.isinf(g).any():
            bad.append({"name": name, "stats": _tensor_stats(g)})
            if len(bad) >= max_items:
                break
    return bad


def _find_nonfinite_optimizer_state(optimizer: torch.optim.Optimizer, max_items: int = 20):
    bad = []
    for p, st in optimizer.state.items():
        for k, v in st.items():
            if torch.is_tensor(v) and (torch.isnan(v).any() or torch.isinf(v).any()):
                bad.append({
                    "state_key": str(k),
                    "param_shape": tuple(p.shape) if torch.is_tensor(p) else None,
                    "stats": _tensor_stats(v),
                })
                if len(bad) >= max_items:
                    return bad
    return bad


def _max_abs_gradient(model: torch.nn.Module):
    gmax = 0.0
    gname = None
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.detach()
        if g.numel() == 0:
            continue
        v = float(g.abs().max().item())
        if v > gmax:
            gmax = v
            gname = n
    return gmax, gname


def _find_first_nonfinite_module(model: torch.nn.Module, samples: torch.Tensor, targets, use_amp: bool = True):
    hooks = []
    first_bad = None
    order = 0

    def _mk_hook(name, module):
        def _hook(_m, _inp, out):
            nonlocal first_bad, order
            order += 1
            if first_bad is not None:
                return
            for t in _iter_tensors(out):
                if t.is_floating_point() and (torch.isnan(t).any() or torch.isinf(t).any()):
                    bad_in = None
                    for ti in _iter_tensors(_inp):
                        if ti.is_floating_point():
                            bad_in = _tensor_stats(ti)
                            break

                    w_stats = _tensor_stats(module.weight) if hasattr(module, "weight") and torch.is_tensor(module.weight) else None
                    b_stats = _tensor_stats(module.bias) if hasattr(module, "bias") and torch.is_tensor(module.bias) and module.bias is not None else None

                    first_bad = {
                        "order": order,
                        "name": name,
                        "type": module.__class__.__name__,
                        "input_stats": bad_in,
                        "stats": _tensor_stats(t),
                        "weight_stats": w_stats,
                        "bias_stats": b_stats,
                    }
                    break
        return _hook

    for name, m in model.named_modules():
        if len(list(m.children())) > 0:
            continue
        hooks.append(m.register_forward_hook(_mk_hook(name, m)))

    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            if use_amp:
                with torch.autocast(device_type=samples.device.type, cache_enabled=True):
                    _ = model(samples, targets=targets)
            else:
                _ = model(samples, targets=targets)
    except Exception as e:
        if first_bad is None:
            first_bad = {"error": repr(e)}
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)

    return first_bad



def train_one_epoch(self_lr_scheduler, lr_scheduler, model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0, **kwargs):
    epoch_start_time = time.time()
    model.train()
    enforce_frozen_eval(model)
    criterion.train()
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)

    print_freq = kwargs.get('print_freq', 10)
    writer :SummaryWriter = kwargs.get('writer', None)

    ema :ModelEMA = kwargs.get('ema', None)
    scaler :GradScaler = kwargs.get('scaler', None)
    lr_warmup_scheduler :Warmup = kwargs.get('lr_warmup_scheduler', None)
    # Full-parameter/gradient finite checks are expensive; keep them opt-in for debugging.
    nan_debug_checks = kwargs.get('nan_debug_checks', False)

    cur_iters = epoch * len(data_loader)
    nan_probe_done = False

    for i, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        if nan_debug_checks:
            bad_params_pre = _find_nonfinite_parameters(model, max_items=5)
            if len(bad_params_pre) > 0:
                print(f"[train_one_epoch] Parameters already non-finite before forward: {bad_params_pre}", flush=True)
                state = model.state_dict()
                dist_utils.save_on_master({'model': state}, "./NaN.pth")
                raise RuntimeError("Parameters are NaN/Inf before forward")
        global_step = epoch * len(data_loader) + i
        metas = dict(epoch=epoch, step=i, global_step=global_step, epoch_step=len(data_loader))

        if scaler is not None:
            with torch.autocast(device_type=str(device), cache_enabled=True):
                outputs = model(samples, targets=targets)

            if torch.isnan(outputs['pred_boxes']).any() or torch.isinf(outputs['pred_boxes']).any():
                print('[train_one_epoch] Non-finite pred_boxes detected, skip this iteration.', flush=True)
                if not nan_probe_done:
                    bad = _find_first_nonfinite_module(model, samples, targets, use_amp=True)
                    print(f"[NaN PROBE] first non-finite module: {bad}", flush=True)
                    bad_params = _find_nonfinite_parameters(model)
                    if len(bad_params) > 0:
                        print(f"[NaN PROBE] non-finite parameters found (top {len(bad_params)}): {bad_params}", flush=True)
                    nan_probe_done = True
                print(outputs['pred_boxes'])
                state = model.state_dict()
                new_state = {}
                for key, value in model.state_dict().items():
                    # Replace 'module' with 'model' in each key
                    new_key = key.replace('module.', '')
                    # Add the updated key-value pair to the state dictionary
                    state[new_key] = value
                new_state['model'] = state
                dist_utils.save_on_master(new_state, "./NaN.pth")
                optimizer.zero_grad(set_to_none=True)
                continue

            with torch.autocast(device_type=str(device), enabled=False):
                loss_dict = criterion(outputs, targets, **metas)

            loss = sum(loss_dict.values())
            if not torch.isfinite(loss).all():
                print(f"[train_one_epoch] Non-finite loss detected ({loss.item()}), skip optimizer step.", flush=True)
                optimizer.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)
            if nan_debug_checks:
                bad_grads = _find_nonfinite_gradients(model, max_items=10)
                if len(bad_grads) > 0:
                    print(f"[train_one_epoch] Non-finite gradients detected, skip optimizer step: {bad_grads}", flush=True)
                    optimizer.zero_grad(set_to_none=True)
                    scaler.update()
                    continue

                gmax, gname = _max_abs_gradient(model)
                if gmax > 1e4:
                    print(f"[train_one_epoch] Warning: very large gradient max={gmax:.4e} at {gname}", flush=True)

            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

            scaler.step(optimizer)
            scaler.update()
            if nan_debug_checks:
                bad_params_post = _find_nonfinite_parameters(model, max_items=5)
                if len(bad_params_post) > 0:
                    print(f"[train_one_epoch] Parameters became non-finite right after optimizer step: {bad_params_post}", flush=True)
                    bad_opt = _find_nonfinite_optimizer_state(optimizer, max_items=10)
                    if len(bad_opt) > 0:
                        print(f"[train_one_epoch] Non-finite optimizer states found: {bad_opt}", flush=True)
                    state = model.state_dict()
                    dist_utils.save_on_master({'model': state}, "./NaN.pth")
                    raise RuntimeError("Parameters became NaN/Inf right after optimizer step")
            optimizer.zero_grad()

        else:
            outputs = model(samples, targets=targets)
            if torch.isnan(outputs['pred_boxes']).any() or torch.isinf(outputs['pred_boxes']).any():
                print('[train_one_epoch] Non-finite pred_boxes detected, skip this iteration.', flush=True)
                if not nan_probe_done:
                    bad = _find_first_nonfinite_module(model, samples, targets, use_amp=False)
                    print(f"[NaN PROBE] first non-finite module: {bad}", flush=True)
                    bad_params = _find_nonfinite_parameters(model)
                    if len(bad_params) > 0:
                        print(f"[NaN PROBE] non-finite parameters found (top {len(bad_params)}): {bad_params}", flush=True)
                    nan_probe_done = True
                optimizer.zero_grad(set_to_none=True)
                continue
            loss_dict = criterion(outputs, targets, **metas)

            loss : torch.Tensor = sum(loss_dict.values())
            if not torch.isfinite(loss).all():
                print(f"[train_one_epoch] Non-finite loss detected ({loss.item()}), skip optimizer step.", flush=True)
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.zero_grad()
            loss.backward()

            if nan_debug_checks:
                bad_grads = _find_nonfinite_gradients(model, max_items=10)
                if len(bad_grads) > 0:
                    print(f"[train_one_epoch] Non-finite gradients detected, skip optimizer step: {bad_grads}", flush=True)
                    optimizer.zero_grad(set_to_none=True)
                    continue

                gmax, gname = _max_abs_gradient(model)
                if gmax > 1e4:
                    print(f"[train_one_epoch] Warning: very large gradient max={gmax:.4e} at {gname}", flush=True)

            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

            optimizer.step()
            if nan_debug_checks:
                bad_params_post = _find_nonfinite_parameters(model, max_items=5)
                if len(bad_params_post) > 0:
                    print(f"[train_one_epoch] Parameters became non-finite right after optimizer step: {bad_params_post}", flush=True)
                    bad_opt = _find_nonfinite_optimizer_state(optimizer, max_items=10)
                    if len(bad_opt) > 0:
                        print(f"[train_one_epoch] Non-finite optimizer states found: {bad_opt}", flush=True)
                    state = model.state_dict()
                    dist_utils.save_on_master({'model': state}, "./NaN.pth")
                    raise RuntimeError("Parameters became NaN/Inf right after optimizer step")

        # 在每个 epoch 开始时打印 optimizer 各参数组 lr（第一个迭代时打印一次）
        if i == 0:
            try:
                pg_lrs = [float(pg.get('lr', pg.get('initial_lr', float('nan')))) for pg in optimizer.param_groups]
                lines = [f'  pg{i}: {lr:.6e}' for i, lr in enumerate(pg_lrs)]
                print('Param group lrs:\n' + '\n'.join(lines), flush=True)
            except Exception:
                print('Warning: failed to read optimizer.param_groups lrs', flush=True)

        # ema
        if ema is not None:
            ema.update(model)

        if self_lr_scheduler:
            optimizer = lr_scheduler.step(cur_iters + i, optimizer)
        else:
            if lr_warmup_scheduler is not None:
                lr_warmup_scheduler.step()

        loss_dict_reduced = dist_utils.reduce_dict(loss_dict)
        loss_value = sum(loss_dict_reduced.values())

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        metric_logger.update(loss=loss_value, **loss_dict_reduced)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
        # # Debug: 打印 optimizer 各参数组当前学习率（逐行，调试用）
        # pg_lrs = [float(pg.get('lr', pg.get('initial_lr', float('nan')))) for pg in optimizer.param_groups]
        # lines = [f'  pg{i}: {lr:.6e}' for i, lr in enumerate(pg_lrs)]
        # print('Param group lrs:\n' + '\n'.join(lines), flush=True)
        if writer and dist_utils.is_main_process() and global_step % 100 == 0:
            writer.add_scalar('Loss/total', loss_value.item(), global_step)
            for j, pg in enumerate(optimizer.param_groups):
                writer.add_scalar(f'Lr/pg_{j}', pg['lr'], global_step)
            for k, v in loss_dict_reduced.items():
                writer.add_scalar(f'Loss/{k}', v.item(), global_step)

        # 每隔 print_freq 输出一次当前的平均统计，并再次打印 param-group lr（便于查看训练中实际生效的 lr）
        if (i + 1) % print_freq == 0:
            try:
                pg_lrs = [float(pg.get('lr', pg.get('initial_lr', float('nan')))) for pg in optimizer.param_groups]
                lines = [f'  pg{i}: {lr:.6e}' for i, lr in enumerate(pg_lrs)]
                print('Param group lrs:\n' + '\n'.join(lines), flush=True)
            except Exception:
                pass
            print("Averaged stats:", metric_logger)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    stats_dict = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    epoch_total_time = time.time() - epoch_start_time
    num_iters = max(1, len(data_loader))
    stats_dict['s_per_it'] = epoch_total_time / num_iters
    stats_dict['epoch_total_time_sec'] = epoch_total_time
    return stats_dict


@torch.no_grad()
def evaluate(model: torch.nn.Module, criterion: torch.nn.Module, postprocessor, data_loader, coco_evaluator: CocoEvaluator, device):
    eval_start_time = time.time()
    model.eval()
    criterion.eval()
    coco_evaluator.cleanup()

    metric_logger = MetricLogger(delimiter="  ")
    # metric_logger.add_meter('class_error', SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Test:'

    # iou_types = tuple(k for k in ('segm', 'bbox') if k in postprocessor.keys())
    iou_types = coco_evaluator.iou_types
    # coco_evaluator = CocoEvaluator(base_ds, iou_types)
    # coco_evaluator.coco_eval[iou_types[0]].params.iouThrs = [0, 0.1, 0.5, 0.75]

    for samples, targets in metric_logger.log_every(data_loader, 10, header):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples)

        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)

        results = postprocessor(outputs, orig_target_sizes)

        # if 'segm' in postprocessor.keys():
        #     target_sizes = torch.stack([t["size"] for t in targets], dim=0)
        #     results = postprocessor['segm'](results, outputs, orig_target_sizes, target_sizes)

        res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        if coco_evaluator is not None:
            coco_evaluator.update(res)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()

    # accumulate predictions from all images
    if coco_evaluator is not None:
        coco_evaluator.accumulate()
        coco_evaluator.summarize()

    stats = {}
    # stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    if coco_evaluator is not None:
        if 'bbox' in iou_types:
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()
        if 'segm' in iou_types:
            stats['coco_eval_masks'] = coco_evaluator.coco_eval['segm'].stats.tolist()

    eval_total_time = time.time() - eval_start_time
    num_iters = max(1, len(data_loader))
    stats['s_per_it'] = eval_total_time / num_iters
    stats['total_time_sec'] = eval_total_time

    return stats, coco_evaluator
