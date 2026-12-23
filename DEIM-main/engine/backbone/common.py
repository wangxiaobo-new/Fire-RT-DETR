"""
Copied from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

# 模块说明：包含骨干网络常用的卷积/归一化/激活工具类与函数。
# - `ConvNormLayer`: 卷积 + 批归一化 + 激活 的组合层。
# - `FrozenBatchNorm2d`: 固定参数（冻结）的 BatchNorm2d 实现。
# - `freeze_batch_norm2d`: 将模块中的 BatchNorm2d 替换为 FrozenBatchNorm2d。
# - `get_activation`: 根据字符串或传入模块获取激活函数模块。

import torch
import torch.nn as nn


class ConvNormLayer(nn.Module):
    # 类 `ConvNormLayer`:
    # 简要：将卷积、批归一化（BatchNorm2d）和激活函数组合为一个模块。
    # 用途：便于在骨干网络或头部构建标准的卷积变换层，act 可传入字符串或 nn.Module。
    def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
        super().__init__()
        self.conv = nn.Conv2d(
            ch_in,
            ch_out,
            kernel_size,
            stride,
            padding=(kernel_size-1)//2 if padding is None else padding,
            bias=bias)
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class FrozenBatchNorm2d(nn.Module):
    """copy and modified from https://github.com/facebookresearch/detr/blob/master/models/backbone.py
    BatchNorm2d where the batch statistics and the affine parameters are fixed.
    Copy-paste from torchvision.misc.ops with added eps before rqsrt,
    without which any other models than torchvision.models.resnet[18,34,50,101]
    produce nans.
    """
    # 类 `FrozenBatchNorm2d`:
    # 简要：实现一种“冻结”参数的 BatchNorm2d，保存 running mean/var 与仿射参数为常量。
    # 用途：在迁移学习或特定骨干中使用，避免训练时更新 BN 的统计量，减少数值不稳定性。
    def __init__(self, num_features, eps=1e-5):
        super(FrozenBatchNorm2d, self).__init__()
        n = num_features
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))
        self.eps = eps
        self.num_features = n

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        num_batches_tracked_key = prefix + 'num_batches_tracked'
        if num_batches_tracked_key in state_dict:
            del state_dict[num_batches_tracked_key]

        super(FrozenBatchNorm2d, self)._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)

    def forward(self, x):
        # move reshapes to the beginning
        # to make it fuser-friendly
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        scale = w * (rv + self.eps).rsqrt()
        bias = b - rm * scale
        return x * scale + bias

    def extra_repr(self):
        return (
            "{num_features}, eps={eps}".format(**self.__dict__)
        )

def freeze_batch_norm2d(module: nn.Module) -> nn.Module:
    # 函数 `freeze_batch_norm2d`:
    # 简要：递归遍历给定模块的子模块，将所有 `nn.BatchNorm2d` 替换为 `FrozenBatchNorm2d`。
    # 用途：在构建或加载预训练骨干后调用，以在整个网络中冻结 BN 行为。
    if isinstance(module, nn.BatchNorm2d):
        module = FrozenBatchNorm2d(module.num_features)
    else:
        for name, child in module.named_children():
            _child = freeze_batch_norm2d(child)
            if _child is not child:
                setattr(module, name, _child)
    return module


def get_activation(act: str, inplace: bool=True):
    """get activation
    """
    # 函数 `get_activation`:
    # 简要：根据传入的字符串（或直接传入的 nn.Module）返回对应的激活模块实例。
    # 支持：'silu'/'swish', 'relu', 'leaky_relu', 'gelu', 'hardsigmoid' 等。若 act 为 None，则返回 Identity。
    if act is None:
        return nn.Identity()

    elif isinstance(act, nn.Module):
        return act

    act = act.lower()

    if act == 'silu' or act == 'swish':
        m = nn.SiLU()

    elif act == 'relu':
        m = nn.ReLU()

    elif act == 'leaky_relu':
        m = nn.LeakyReLU()

    elif act == 'silu':
        m = nn.SiLU()

    elif act == 'gelu':
        m = nn.GELU()

    elif act == 'hardsigmoid':
        m = nn.Hardsigmoid()

    else:
        raise RuntimeError('')

    if hasattr(m, 'inplace'):
        m.inplace = inplace

    return m
