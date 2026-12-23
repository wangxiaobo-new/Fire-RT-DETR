"""
D-FINE: Redefine Regression Task of DETRs as Fine-grained Distribution Refinement
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright (c) 2023 lyuwenyu. All Rights Reserved.
"""


import torch
import torch.nn as nn

import math
from copy import deepcopy

from ..core import register
from ..misc import dist_utils

__all__ = ['ModelEMA']


@register()
class ModelEMA(object):
    """
        ModelEMA
        ----------------
        英文说明：
        Model Exponential Moving Average from https://github.com/rwightman/pytorch-image-models
        Keep a moving average of everything in the model state_dict (parameters and buffers).
        This is intended to allow functionality like
        https://www.tensorflow.org/api_docs/python/tf/train/ExponentialMovingAverage
        A smoothed version of the weights is necessary for some training schemes to perform well.
        This class is sensitive where it is initialized in the sequence of model init,
        GPU assignment and distributed training wrappers.

        中文说明：
        本类用于维护模型参数（包括 buffers）的指数移动平均（EMA）副本。训练过程中调用
        `update(model)` 会根据衰减系数把当前模型参数融合进 EMA 副本，从而得到一组更平滑、
        更稳定的权重。常用于评估/推理阶段以提升泛化性能。

        构造参数：
            - model (nn.Module): 需跟踪的模型（会被 deepcopy 并置为 eval 模式）
            - decay (float): EMA 衰减系数，通常接近 1（例如 0.9999）
            - warmups (int): 衰减的 ramp-up 长度，用于训练初期缓慢增加衰减
            - start (int): 在开始 update 之前跳过的步骤数

        主要方法：
            - update(model): 根据当前模型参数更新 EMA 副本（不参与反向传播）
            - to(...): 把 EMA 的副本移动到指定设备
            - state_dict()/load_state_dict(): 保存与恢复 EMA 状态

        注意：EMA 会占用一份与模型相同大小的额外显存（或内存），恢复 checkpoint 时
        若存在 `ema` 字段，通常用 `state['ema']['module']` 作为评估权重。
    """
    def __init__(self, model: nn.Module, decay: float=0.9999, warmups: int=1000, start: int=0):
        super().__init__()

        self.module = deepcopy(dist_utils.de_parallel(model)).eval()
        # if next(model.parameters()).device.type != 'cpu':
        #     self.module.half()  # FP16 EMA

        self.decay = decay
        self.warmups = warmups
        self.before_start = 0
        self.start = start
        self.updates = 0  # number of EMA updates
        if warmups == 0:
            self.decay_fn = lambda x: decay
        else:
            self.decay_fn = lambda x: decay * (1 - math.exp(-x / warmups))  # decay exponential ramp (to help early epochs)

        for p in self.module.parameters():
            p.requires_grad_(False)


    def update(self, model: nn.Module):
        if self.before_start < self.start:
            self.before_start += 1
            return
        # Update EMA parameters
        with torch.no_grad():
            self.updates += 1
            d = self.decay_fn(self.updates)
            msd = dist_utils.de_parallel(model).state_dict()
            for k, v in self.module.state_dict().items():
                if v.dtype.is_floating_point:
                    v *= d
                    v += (1 - d) * msd[k].detach()

    def to(self, *args, **kwargs):
        self.module = self.module.to(*args, **kwargs)
        return self

    def state_dict(self, ):
        return dict(module=self.module.state_dict(), updates=self.updates)

    def load_state_dict(self, state, strict=True):
        self.module.load_state_dict(state['module'], strict=strict)
        if 'updates' in state:
            self.updates = state['updates']

    def forwad(self, ):
        raise RuntimeError('ema...')

    def extra_repr(self) -> str:
        return f'decay={self.decay}, warmups={self.warmups}'



class ExponentialMovingAverage(torch.optim.swa_utils.AveragedModel):
    """
    ExponentialMovingAverage

    英文说明：
    Maintains moving averages of model parameters using an exponential decay.
    ``ema_avg = decay * avg_model_param + (1 - decay) * model_param``
    `torch.optim.swa_utils.AveragedModel` is used to compute the EMA with a custom decay_fn.

    中文说明：
    这是基于 `torch.optim.swa_utils.AveragedModel` 的 EMA 封装，提供一种可插拔的
    衰减函数（`decay_fn`），在内部按已更新次数调整衰减率。可用于替代自实现的
    `ModelEMA` 或与之互补。
    """
    def __init__(self, model, decay, device="cpu", use_buffers=True):

        self.decay_fn = lambda x: decay * (1 - math.exp(-x / 2000))

        def ema_avg(avg_model_param, model_param, num_averaged):
            decay = self.decay_fn(num_averaged)
            return decay * avg_model_param + (1 - decay) * model_param

        super().__init__(model, device, ema_avg, use_buffers=use_buffers)
