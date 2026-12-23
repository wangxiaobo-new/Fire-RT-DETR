"""Config-driven module / parameter freezing for DEIM training.

Add a top-level ``freeze`` block to a training YAML config, for example::

    freeze:
      # 只训练这些模块路径下的参数（点分前缀，相对模型根节点）
      trainable_modules: ['decoder', 'encoder.hfp_laterals']
      # 这些模块/参数被强制冻结（优先级高于 trainable_*）
      frozen_modules: ['backbone']
      # 可选：按完整参数名做正则过滤
      trainable_params: ['^decoder\\.']
      frozen_params: ['^backbone\\.conv1\\.']
      # 完全冻结子模块里的 BatchNorm 是否保持 eval 模式（不更新 running stats）
      freeze_bn_stats: true

Semantics
---------
* If ``trainable_modules`` is given (non-empty), a parameter is trainable only
  when its name matches at least one module path prefix.
* If ``trainable_params`` is given (non-empty), a parameter is trainable only
  when its full name matches at least one regular expression.
* When both are provided, both conditions must hold.
* ``frozen_modules`` / ``frozen_params`` always force ``requires_grad=False``.
* Fully frozen ``BatchNorm`` modules are excluded from ``model.train()`` via
  :func:`enforce_frozen_eval` so their running statistics stay unchanged.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List

import torch
import torch.nn as nn


_ALLOWED_KEYS = {
    'trainable_modules',
    'frozen_modules',
    'trainable_params',
    'frozen_params',
    'freeze_bn_stats',
}


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def _module_prefix_match(param_name: str, prefix: str) -> bool:
    prefix = str(prefix).strip().rstrip('.')
    if not prefix:
        return False
    return param_name == prefix or param_name.startswith(prefix + '.')


def _regex_match(param_name: str, pattern: str) -> bool:
    return re.search(str(pattern), param_name) is not None


def _base_module(model: nn.Module) -> nn.Module:
    """Unwrap DistributedDataParallel / DataParallel / custom ``.module`` wrappers."""
    base = model
    seen = set()
    while hasattr(base, 'module') and isinstance(base.module, nn.Module) and id(base) not in seen:
        seen.add(id(base))
        base = base.module
    return base


def apply_freeze_spec(model: nn.Module, spec: Any, verbose: bool = True) -> Dict[str, Any]:
    """Apply a freeze specification to ``model`` in-place.

    Returns a JSON-serialisable summary dict and stores it on the model as
    ``model._freeze_info`` for :func:`enforce_frozen_eval`.
    """
    if not spec:
        return {}

    if not isinstance(spec, dict):
        raise TypeError(f'freeze spec must be a mapping, got {type(spec)}: {spec!r}')

    unknown = set(spec.keys()) - _ALLOWED_KEYS
    if unknown:
        raise ValueError(f'Unknown keys in `freeze` config: {sorted(unknown)}')

    trainable_modules = _as_list(spec.get('trainable_modules'))
    frozen_modules = _as_list(spec.get('frozen_modules'))
    trainable_params = _as_list(spec.get('trainable_params'))
    frozen_params = _as_list(spec.get('frozen_params'))
    freeze_bn_stats = bool(spec.get('freeze_bn_stats', True))

    named_params = [(name, p) for name, p in model.named_parameters()]
    if not named_params:
        raise ValueError('apply_freeze_spec: model has no parameters')

    # Non-floating parameters (e.g. integer counters registered as Parameter) cannot
    # require gradients; leave them untouched and exclude from trainable accounting.
    skipped_non_float = [name for name, p in named_params
                         if not (p.is_floating_point() or p.is_complex())]
    named_params = [(name, p) for name, p in named_params
                    if p.is_floating_point() or p.is_complex()]
    if not named_params:
        raise ValueError('apply_freeze_spec: model has no floating-point parameters')

    def is_allowed_by_trainable_filters(name: str) -> bool:
        if trainable_modules and not any(_module_prefix_match(name, p) for p in trainable_modules):
            return False
        if trainable_params and not any(_regex_match(name, p) for p in trainable_params):
            return False
        return True

    def is_forced_frozen(name: str) -> bool:
        if frozen_modules and any(_module_prefix_match(name, p) for p in frozen_modules):
            return True
        if frozen_params and any(_regex_match(name, p) for p in frozen_params):
            return True
        return False

    trainable_names: List[str] = []
    frozen_names: List[str] = []
    for name, param in named_params:
        keep_trainable = is_allowed_by_trainable_filters(name) and not is_forced_frozen(name)
        param.requires_grad_(keep_trainable)
        (trainable_names if keep_trainable else frozen_names).append(name)

    if not trainable_names:
        raise ValueError(
            'apply_freeze_spec: freeze config leaves 0 trainable parameters; '
            f'spec={spec!r}'
        )

    # Warn about filters that did not match any parameter name.
    unmatched: List[str] = []
    for p in trainable_modules:
        if not any(_module_prefix_match(n, p) for n, _ in named_params):
            unmatched.append(f'trainable_modules:{p}')
    for p in frozen_modules:
        if not any(_module_prefix_match(n, p) for n, _ in named_params):
            unmatched.append(f'frozen_modules:{p}')
    for p in trainable_params:
        if not any(_regex_match(n, p) for n, _ in named_params):
            unmatched.append(f'trainable_params:{p}')
    for p in frozen_params:
        if not any(_regex_match(n, p) for n, _ in named_params):
            unmatched.append(f'frozen_params:{p}')
    if unmatched and verbose:
        print(f'[freeze] WARNING: patterns matched no parameters: {unmatched}')

    # BatchNorm modules whose entire parameter subtree is frozen should stay in
    # eval mode during training so running stats are untouched.
    frozen_eval_modules: List[str] = []
    if freeze_bn_stats:
        for mod_name, module in model.named_modules():
            if not mod_name:
                continue
            if not isinstance(module, nn.modules.batchnorm._BatchNorm):
                continue
            sub_params = [p for p in module.parameters(recurse=True)]
            if sub_params and all(not p.requires_grad for p in sub_params):
                frozen_eval_modules.append(mod_name)

    total_params = sum(p.numel() for _, p in named_params)
    trainable_numel = sum(p.numel() for n, p in named_params if p.requires_grad)
    frozen_numel = total_params - trainable_numel

    summary: Dict[str, Any] = {
        'spec': {
            'trainable_modules': trainable_modules,
            'frozen_modules': frozen_modules,
            'trainable_params': trainable_params,
            'frozen_params': frozen_params,
            'freeze_bn_stats': freeze_bn_stats,
        },
        'total_parameters': int(total_params),
        'trainable_parameters': int(trainable_numel),
        'frozen_parameters': int(frozen_numel),
        'trainable_ratio': (float(trainable_numel) / float(total_params)) if total_params else 0.0,
        'num_parameter_tensors_trainable': len(trainable_names),
        'num_parameter_tensors_frozen': len(frozen_names),
        'frozen_eval_bn_modules': frozen_eval_modules,
        'unmatched_patterns': unmatched,
        'skipped_non_float_params': skipped_non_float,
        'trainable_param_names_preview': trainable_names[:20],
        'frozen_param_names_preview': frozen_names[:20],
    }

    base = _base_module(model)
    base._freeze_info = {
        'freeze_bn_stats': freeze_bn_stats,
        'frozen_eval_modules': frozen_eval_modules,
    }
    # ``model._freeze_info`` is frequently read on the wrapped model directly.
    if model is not base:
        try:
            setattr(model, '_freeze_info', base._freeze_info)
        except Exception:
            pass

    if verbose:
        print(
            '[freeze] trainable params: {:,} / {:,} ({:.1%}) | frozen tensors: {} '
            '| frozen BN(eval): {}'.format(
                summary['trainable_parameters'],
                summary['total_parameters'],
                summary['trainable_ratio'],
                summary['num_parameter_tensors_frozen'],
                len(frozen_eval_modules),
            ),
            flush=True,
        )
    return summary


def enforce_frozen_eval(model: nn.Module) -> None:
    """Put fully frozen BatchNorm modules back to eval mode after ``model.train()``."""
    base = _base_module(model)
    info = getattr(base, '_freeze_info', None)
    if not info or not info.get('freeze_bn_stats'):
        return
    names = set(info.get('frozen_eval_modules') or [])
    if not names:
        return
    for mod_name, module in base.named_modules():
        if mod_name in names:
            module.eval()
