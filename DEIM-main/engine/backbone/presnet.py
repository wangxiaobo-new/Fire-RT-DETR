"""
Copied from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from collections import OrderedDict
from functools import partial
from typing import Optional, Union, Tuple, Callable, List

from .common import get_activation, FrozenBatchNorm2d
from ..deim.BlockAttnRes import (
    BlockInputAttnRes,
    MemoryBank,
    MemoryState,
)

from ..core import register
import os
from .wtconv.wtconv2d import WTConv2d


__all__ = ['PResNet', 'PResNet_dense', 'PResNet_true_dense', 'PResNet_latent_dense']


ResNet_cfg = {
    18: [2, 2, 2, 2],
    34: [3, 4, 6, 3],
    50: [3, 4, 6, 3],
    60: [3, 3, 9, 3], # 非标准配置仿transformer
    70: [3, 4, 6, 3], # 非标准配置仿transformer
    101: [3, 4, 23, 3],
    # 152: [3, 8, 36, 3],
}


donwload_url = {
    18: 'https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet18_vd_pretrained_from_paddle.pth',
    34: 'https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet34_vd_pretrained_from_paddle.pth',
    50: 'https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet50_vd_ssld_v2_pretrained_from_paddle.pth',
    101: 'https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet101_vd_ssld_pretrained_from_paddle.pth',
}

local_weights = {
    18: "ResNet18_vd_pretrained_from_paddle.pth",
    34: "ResNet34_vd_pretrained_from_paddle.pth",
    50: "ResNet50_vd_ssld_v2_pretrained_from_paddle.pth",
    101: "ResNet101_vd_ssld_pretrained_from_paddle.pth"
}


def _format_key_preview(keys, limit=8):
    if not keys:
        return '[]'
    preview = keys[:limit]
    suffix = '' if len(keys) <= limit else f' ... (+{len(keys) - limit} more)'
    return f"{preview}{suffix}"


def _is_dense_specific_key(key: str) -> bool:
    dense_markers = (
        '.fusions.',
        '.memory_allocator.',
        '.growth_projections.',
        '.stage_input_adapter.',
        '.stage_input_summary.',
        '.dense_blocks.',
        '.stage_output_adapter.',
        '.stage_entry.',
        '.latent_dense_blocks.',
        '.stage_exit_adapter.',
    )
    return any(marker in key for marker in dense_markers)


def _load_matching_state_dict(model, state_dict, load_mode='all_matched', log_prefix='Backbone', verbose=True):
    model_state = model.state_dict()
    loadable_state = {}
    skipped_mode = []
    skipped_missing = []
    skipped_shape = []

    for key, value in state_dict.items():
        if load_mode == 'resnet_only' and _is_dense_specific_key(key):
            skipped_mode.append(key)
            continue
        if key not in model_state:
            skipped_missing.append(key)
            continue
        if tuple(model_state[key].shape) != tuple(value.shape):
            skipped_shape.append(key)
            continue
        loadable_state[key] = value

    incompatible = model.load_state_dict(loadable_state, strict=False)
    dense_missing = [key for key in incompatible.missing_keys if _is_dense_specific_key(key)]
    other_missing = [key for key in incompatible.missing_keys if not _is_dense_specific_key(key)]

    if verbose:
        print(f'{log_prefix} pretrained load mode: {load_mode}')
        print(f'{log_prefix} loaded tensors: {len(loadable_state)}')
        if dense_missing:
            print(
                f'{log_prefix} newly initialized dense tensors ({len(dense_missing)}): '
                f'{_format_key_preview(dense_missing)}'
            )
        if other_missing:
            print(
                f'{log_prefix} missing non-dense tensors ({len(other_missing)}): '
                f'{_format_key_preview(other_missing)}'
            )
        if incompatible.unexpected_keys:
            print(
                f'{log_prefix} unexpected checkpoint tensors ({len(incompatible.unexpected_keys)}): '
                f'{_format_key_preview(incompatible.unexpected_keys)}'
            )
        if skipped_mode:
            print(
                f'{log_prefix} skipped by load mode ({len(skipped_mode)}): '
                f'{_format_key_preview(skipped_mode)}'
            )
        if skipped_missing:
            print(
                f'{log_prefix} checkpoint keys absent in current model ({len(skipped_missing)}): '
                f'{_format_key_preview(skipped_missing)}'
            )
        if skipped_shape:
            print(
                f'{log_prefix} checkpoint keys with shape mismatch ({len(skipped_shape)}): '
                f'{_format_key_preview(skipped_shape)}'
            )

    return incompatible


def _scalar_stats(values: torch.Tensor) -> dict[str, float] | None:
    flat = values.detach().float().reshape(-1)
    if flat.numel() == 0:
        return None
    std = flat.std(unbiased=False) if flat.numel() > 1 else flat.new_zeros(())
    return {
        'mean': float(flat.mean()),
        'std': float(std),
        'min': float(flat.min()),
        'max': float(flat.max()),
    }


def _tensor_rms_stats(x: torch.Tensor) -> dict[str, float] | None:
    tensor = x.detach().float()
    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(0)
    flat = tensor.flatten(1)
    rms = flat.pow(2).mean(dim=1).sqrt()
    return _scalar_stats(rms)


def _tensor_cosine_stats(x: torch.Tensor, y: torch.Tensor) -> dict[str, float] | None:
    x_tensor = x.detach().float()
    y_tensor = y.detach().float()
    if x_tensor.dim() == 1:
        x_tensor = x_tensor.unsqueeze(0)
    if y_tensor.dim() == 1:
        y_tensor = y_tensor.unsqueeze(0)
    x_flat = x_tensor.flatten(1)
    y_flat = y_tensor.flatten(1)
    if tuple(x_flat.shape) != tuple(y_flat.shape):
        return None
    cosine = F.cosine_similarity(x_flat, y_flat, dim=1, eps=1e-8)
    return _scalar_stats(cosine)


def _build_score_feature(x: torch.Tensor, mode: str = 'gap') -> torch.Tensor:
    if x.dim() != 4:
        raise ValueError(f'score feature 仅支持 4D 特征图，收到 shape={tuple(x.shape)}')

    if mode == 'spatial_gap':
        return x

    avg_feature = F.adaptive_avg_pool2d(x, 1).flatten(1)
    if mode == 'gap':
        return avg_feature
    if mode == 'avgmax':
        max_feature = F.adaptive_max_pool2d(x, 1).flatten(1)
        return 0.5 * (avg_feature + max_feature)
    if mode == 'saliency_pool':
        batch_size, channels, height, width = x.shape
        saliency_logits = x.detach().float().pow(2).mean(dim=1, keepdim=True)
        saliency_weights = F.softmax(saliency_logits.flatten(2), dim=-1)
        weighted_feature = torch.bmm(
            x.flatten(2),
            saliency_weights.transpose(1, 2).to(dtype=x.dtype),
        ).reshape(batch_size, channels)
        return 0.5 * (avg_feature + weighted_feature)
    raise ValueError(f'不支持的 score_feature_mode: {mode}')

class ConvNormLayer(nn.Module):
    # MODIFIED: support `use_wt`, `wt_levels`, `wt_type` to enable WTConv2d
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
        self.act = get_activation(act)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class BasicBlock(nn.Module):
    """
        ResNet 基本残差块（BasicBlock）。

        结构要点：两层 3x3 卷积（Conv-BN-Act）构成主分支，残差相加后再激活，适用于浅层 ResNet（如 ResNet-18/34）。

        与 `WTConvNeXtBlock` 的主要差异（简要）：
            - 卷积类型：使用标准卷积（`nn.Conv2d`）而非小波/深度卷积（`WTConv2d`）。
            - 归一化：使用 `BatchNorm2d`，对小 batch 值敏感；`WTConvNeXtBlock` 倾向使用 `LayerNorm`/GRN。
            - 结构与表达：`BasicBlock` 更简单、易于复用 ResNet 预训练权重；`WTConvNeXtBlock` 含 MLP、layer-scale 和 drop-path，表示能力更强但实现复杂。
            - 部署与兼容性：`BasicBlock` 对 ONNX/JIT/量化 更友好；`WTConvNeXtBlock` 可能因自定义算子（`WTConv2d`）、`permute` 等在导出/加速上受限。

        选择建议：需要兼容性与快速迁移时优先 `BasicBlock`，追求更现代表征能力且能接受额外实现/部署成本时使用 `WTConvNeXtBlock`。
    """

    def __init__(self, ch_in, ch_out, stride, shortcut, act='relu', variant='b'):
        super().__init__()

        self.shortcut = shortcut

        if not shortcut:
            if variant == 'd' and stride == 2:
                self.short = nn.Sequential(OrderedDict([
                    ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                    ('conv', ConvNormLayer(ch_in, ch_out, 1, 1))
                ]))
            else:
                self.short = ConvNormLayer(ch_in, ch_out, 1, stride)

        self.branch2a = ConvNormLayer(ch_in, ch_out, 3, stride, act=act)
        self.branch2b = ConvNormLayer(ch_out, ch_out, 3, 1, act=None)
        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        out = self.branch2a(x)
        out = self.branch2b(out)
        if self.shortcut:
            short = x
        else:
            short = self.short(x)

        out = out + short
        out = self.act(out)

        return out

class RepVggBlock(nn.Module):
    # 类 `RepVggBlock`：
    # 简要：RepVGG 风格的块，训练时使用并行的 3x3 与 1x1 分支，推理时可 fuse 为单个 3x3 卷积以加速。
    # 用途：在训练期间提升表达能力，在导出/部署时通过 `convert_to_deploy` 将分支融合为单卷积以提高推理效率。
    def __init__(self, ch_in, ch_out, act='relu', alpha: bool=False):
        super().__init__()
        self.ch_in = ch_in
        self.ch_out = ch_out
        self.conv1 = ConvNormLayer(
            ch_in, ch_out, 3, stride=1, padding=1, act=None)
        self.conv2 = ConvNormLayer(
            ch_in, ch_out, 1, stride=1, padding=0, act=None)
        self.act = get_activation(act)

        if alpha:
            self.alpha = nn.Parameter(torch.ones(1, ))
        else:
            self.alpha = None

    def forward(self, x):
        if hasattr(self, 'conv'):
            y = self.conv(x)
        else:
            if self.alpha:
                y = self.conv1(x) + self.alpha * self.conv2(x)
            else:
                y = self.conv1(x) + self.conv2(x)
        y = self.act(y)
        return y

    def convert_to_deploy(self):
        if not hasattr(self, 'conv'):
            self.conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1)

        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv.weight.data = kernel
        self.conv.bias.data = bias

    def get_equivalent_kernel_bias(self):
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)

        if self.alpha:
            return kernel3x3 + self.alpha * self._pad_1x1_to_3x3_tensor(
                kernel1x1), bias3x3 + self.alpha * bias1x1
        else:
            return kernel3x3 + self._pad_1x1_to_3x3_tensor(
                kernel1x1), bias3x3 + bias1x1

    def _pad_1x1_to_3x3_tensor(self, kernel1x1):
        if kernel1x1 is None:
            return 0
        else:
            return F.pad(kernel1x1, [1, 1, 1, 1])

    def _fuse_bn_tensor(self, branch: ConvNormLayer):
        if branch is None:
            return 0, 0
        kernel = branch.conv.weight
        running_mean = branch.norm.running_mean
        running_var = branch.norm.running_var
        gamma = branch.norm.weight
        beta = branch.norm.bias
        eps = branch.norm.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std
    
class EffectiveSELayer(nn.Module):
    """ Effective Squeeze-Excitation
    From `CenterMask : Real-Time Anchor-Free Instance Segmentation` - https://arxiv.org/abs/1911.06667
    """

    # 类 `EffectiveSELayer`：
    # 简要：一种轻量的 SE（Squeeze-Excitation）实现，通过全局平均池化 + 1x1 卷积 + 激活生成通道注意力系数。
    # 用途：为特征通道提供自适应重标定，提升重要通道的响应。

    def __init__(self, channels, act='hardsigmoid'):
        super(EffectiveSELayer, self).__init__()
        self.fc = nn.Conv2d(channels, channels, kernel_size=1, padding=0)
        self.act = get_activation(act)

    def forward(self, x: torch.Tensor):
        x_se = x.mean((2, 3), keepdim=True)
        x_se = self.fc(x_se)
        x_se = self.act(x_se)
        return x * x_se
class CSPResStage(nn.Module):
    # 类 `CSPResStage`：
    # 简要：CSP 风格的 stage 实现，包含下采样、分支卷积与多个 block 的堆叠，以及可选的注意力模块。
    # 用途：构成 CSPResNet 的分层 stage，用于逐级提取并融合通道分支特征。
    def __init__(self,
                 block_fn,
                 ch_in,
                 ch_out,
                 n,
                 stride,
                 act='relu',
                 use_alpha=False):
        super().__init__()
        ch_mid = (ch_in + ch_out) // 2
        if stride == 2:
            self.conv_down = ConvNormLayer(
                ch_in, ch_mid, 3, stride=2, padding=1, act=act)
        else:
            self.conv_down = None
        self.conv1 = ConvNormLayer(ch_mid, ch_mid // 2, 1, act=act)
        self.conv2 = ConvNormLayer(ch_mid, ch_mid // 2, 1, act=act)
        self.blocks = nn.Sequential(*[
            block_fn(
                ch_mid // 2,
                ch_mid // 2,
                act=act,
                shortcut=True,
                use_alpha=use_alpha) for i in range(n)
        ])
        
        self.attn = EffectiveSELayer(ch_mid, act='hardsigmoid')
        
           

        self.conv3 = ConvNormLayer(ch_mid, ch_out, 1, act=act)

    def forward(self, x):
        if self.conv_down is not None:
            x = self.conv_down(x)
        y1 = self.conv1(x)
        y2 = self.blocks(self.conv2(x))
        y = torch.concat([y1, y2], dim=1)
        y = self.attn(y)
        y = self.conv3(y)
        return y

class BottleNeck(nn.Module):
    
    expansion = 4#设4TRUEDENSE跑不起来

    def __init__(self, ch_in, ch_out, stride, shortcut, act='relu', variant='b'):
        super().__init__()

        if variant == 'a':
            stride1, stride2 = stride, 1
        else:
            stride1, stride2 = 1, stride

        width = ch_out

        self.branch2a = ConvNormLayer(ch_in, width, 1, stride1, act=act)
        self.branch2b = ConvNormLayer(width, width, 3, stride2, act=act)
        self.branch2c = ConvNormLayer(width, ch_out * self.expansion, 1, 1)

        self.shortcut = shortcut
        if not shortcut:
            if variant == 'd' and stride == 2:
                self.short = nn.Sequential(OrderedDict([
                    ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                    ('conv', ConvNormLayer(ch_in, ch_out * self.expansion, 1, 1))
                ]))
            else:
                self.short = ConvNormLayer(ch_in, ch_out * self.expansion, 1, stride)

        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        out = self.branch2a(x)
        out = self.branch2b(out)
        out = self.branch2c(out)

        if self.shortcut:
            short = x
        else:
            short = self.short(x)

        out = out + short
        out = self.act(out)

        return out


class Blocks(nn.Module):
    def __init__(self, block, ch_in, ch_out, count, stage_num, act='relu', variant='b'):
        super().__init__()

        self.blocks = nn.ModuleList()
        for i in range(count):
            self.blocks.append(
                block(
                    ch_in,
                    ch_out,
                    stride=2 if i == 0 and stage_num != 2 else 1,
                    shortcut=False if i == 0 else True,
                    variant=variant,
                    act=act)
            )

            if i == 0:
                ch_in = ch_out * block.expansion

    def forward(self, x):
        out = x
        for block in self.blocks:
            out = block(out)
        return out


""" class DenseStageFusion(nn.Module):
    def __init__(
        self,
        input_channels,
        output_channels,
        reduce_ratio=8,
        max_history=2,
        min_history=1,
        act='relu',
        gate_init=0.0,
        history_detach=False,
    ):
        super().__init__()
        self.max_history = max(1, int(max_history))
        self.min_history = max(1, int(min_history))
        self.history_detach = history_detach
        self.history_channels = max(1, output_channels // max(1, int(reduce_ratio)))
        self.summary = ConvNormLayer(output_channels, self.history_channels, 1, 1, act=act)#降维输出到历史块的通道数
        fused_channels = input_channels + self.max_history * self.history_channels
        self.fuse = ConvNormLayer(fused_channels, input_channels, 1, 1, act=None)
        self.gamma = nn.Parameter(torch.full((1,), float(gate_init)))

    def build_input(self, x, history):
        if len(history) < self.min_history:
            return x

        recent = history[-self.max_history:]
        if len(recent) < self.max_history:
            pad = [torch.zeros_like(recent[0]) for _ in range(self.max_history - len(recent))]
            recent = pad + recent
        fused = self.fuse(torch.cat([x] + recent, dim=1))
        return x + self.gamma * fused

    def make_history(self, x):
        summary_source = x.detach() if self.history_detach else x
        return self.summary(summary_source)

    def summarize(self, x):
        return self.make_history(x)
 """


# 历史残留说明:
# 下方三引号包裹的 DenseStageMemory / DenseBlocks 是早期 explicit_memory 实验代码。
# 它们当前不参与运行时: 一方面这整段处在字符串注释里不会执行，
# 另一方面模块后面还有一版同名 DenseBlocks，会被 PResNet_dense 实际绑定和使用。
'''
class DenseStageMemory(nn.Module):
    def __init__(
        self,
        input_channels,
        output_channels,
        max_history=2,
        min_history=1,
        act='relu',
    ):
        super().__init__()
        self.max_history = max(1, int(max_history))
        self.min_history = max(1, int(min_history))
        if output_channels != input_channels:
            raise ValueError(
                'DenseStageMemory 仅用于 stage 内固定宽度 block 之间的 history 融合, '
                f'收到 input_channels={input_channels}, output_channels={output_channels}'
            )
        adapter_channels = input_channels * self.max_history
        self.adapter = nn.Sequential(OrderedDict([
            ('pre_norm', nn.BatchNorm2d(adapter_channels)),
            ('pre_act', get_activation(act)),
            ('compress', nn.Conv2d(adapter_channels, input_channels, 1, 1, bias=False)),
            ('mix', nn.Conv2d(input_channels, input_channels, 3, 1, padding=1, groups=input_channels, bias=False)),
        ]))

    def build_input(self, x, history):
        if len(history) < self.min_history:#历史条目不够时，直接走原始输入，不启用 dense 融合
            return x
        recent = history[-self.max_history:]#只取最近 max_history 条历史特征，不用全部历史
        if len(recent) < self.max_history:#如果历史还没凑满窗口，就补零特征
            pad = [torch.zeros_like(x) for _ in range(self.max_history - len(recent))]#零张量和当前 x 形状完全一致，保证后面拼接维度稳定
            recent = pad + recent
        return self.adapter(torch.cat(recent, dim=1))


class DenseBlocks(nn.Module):

    def __init__(
        self,
        block,
        ch_in,
        ch_out,
        count,
        stage_num,
        act='relu',
        variant='b',
        dense_fusion_mode='explicit_memory',
        dense_max_history=2,
        dense_min_history=1,
        dense_reduce_ratio=8,
        dense_gate_init=0.0,
        dense_history_detach=False,
    ):
        super().__init__()

        self.blocks = nn.ModuleList()
        self.fusions = nn.ModuleList()
        self.history_detach = dense_history_detach
        stage_out_channels = ch_out * block.expansion
        if dense_fusion_mode != 'explicit_memory':
            raise ValueError(f'当前仅支持 dense_fusion_mode=explicit_memory, 收到 {dense_fusion_mode}')
        fusion_cls = DenseStageMemory

        for i in range(count):
            block_input_channels = ch_in
            stride = 2 if i == 0 and stage_num != 2 else 1
            shortcut = False if i == 0 else True
            self.blocks.append(
                block(
                    block_input_channels,
                    ch_out,
                    stride=stride,
                    shortcut=shortcut,
                    variant=variant,
                    act=act,
                )
            )
            if i > 0:
                self.fusions.append(
                    fusion_cls(
                        input_channels=block_input_channels,
                        output_channels=stage_out_channels,
                        reduce_ratio=dense_reduce_ratio,
                        max_history=dense_max_history,
                        min_history=dense_min_history,
                        act=act,
                        history_detach=dense_history_detach,
                    )
                )
            ch_in = stage_out_channels

    def forward(self, x):
        out = x
        history = []
        for idx, block in enumerate(self.blocks):
            if idx > 0:
                out = self.fusions[idx - 1].build_input(out, history)
            out = block(out)
            history.append(out.detach() if self.history_detach else out)
        return out'''
'''
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.569
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.870
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.626
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.675
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.542
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.606
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.456
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.662
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.662
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.723
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.621
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.686
'''
class DenseGrowthProjection(nn.Module):
    """把完整 stage 特征压到小 growth 通道，供旧版 progressive 路线存 history。"""

    def __init__(self, input_channels, growth_channels, act='relu'):
        super().__init__()
        self.norm = nn.BatchNorm2d(input_channels)
        self.act = get_activation(act)
        self.project = nn.Conv2d(input_channels, growth_channels, kernel_size=1, stride=1, bias=False)

    def forward(self, x):
        return self.project(self.act(self.norm(x)))






def _build_dense_fusion_norm(norm_type, channels, groups_hint=4):
    """为 mem 分支构造归一化层，支持 BN/GN/LN 的轻量切换。"""
    norm_type = str(norm_type).lower()
    if norm_type == 'bn':
        return nn.BatchNorm2d(channels)
    if norm_type == 'ln':
        return nn.GroupNorm(1, channels)
    if norm_type != 'gn':
        raise ValueError(f'不支持的 dense memory norm: {norm_type}')

    num_groups = min(int(groups_hint), int(channels))
    while num_groups > 1 and channels % num_groups != 0:
        num_groups -= 1
    return nn.GroupNorm(num_groups, channels)



class DenseStageFusion(nn.Module):
    """旧版 progressive 路线的线性 history 融合器。"""

    def __init__(self, history_slots, growth_channels, output_channels, act='relu', gate_init=0.0):
        super().__init__()
        self.history_slots = int(history_slots)
        if self.history_slots <= 0:
            raise ValueError(f'history_slots 必须为正数，收到 {history_slots}')
        self.history_weights = nn.Parameter(torch.zeros(self.history_slots))
        self.history_weights.data[-1] = 1.0
        self.norm = nn.BatchNorm2d(growth_channels)
        self.act = get_activation(act)
        self.expand = nn.Conv2d(growth_channels, output_channels, kernel_size=1, stride=1, bias=False)
        self.channel_gate = nn.Parameter(
            torch.full((1, output_channels, 1, 1), float(gate_init))
        )

    def forward(self, x, history):
        if not history:
            return x
        if len(history) != self.history_slots:
            raise ValueError(
                f'DenseStageFusion 期望 {self.history_slots} 条历史，收到 {len(history)}'
            )
        stacked = torch.stack(history, dim=1)
        weights = self.history_weights.view(1, self.history_slots, 1, 1, 1)
        fused = (stacked * weights).sum(dim=1)
        fused = self.expand(self.act(self.norm(fused)))
        return x + self.channel_gate * fused



def _infer_act_name(act_module: nn.Module):
    if isinstance(act_module, nn.Identity):
        return None
    if isinstance(act_module, nn.ReLU):
        return 'relu'
    if isinstance(act_module, nn.SiLU):
        return 'silu'
    if isinstance(act_module, nn.GELU):
        return 'gelu'
    return 'relu'



# class AttnResBottleNeck(BottleNeck):
#     """首版 history-only input-base BottleNeck。"""

#     def __init__(
#         self,
#         ch_in,
#         ch_out,
#         stride,
#         shortcut,
#         act='relu',
#         variant='b',
#         block_index: int = 0,
#         block_input_attnres: BlockInputAttnRes | None = None,
#     ):
#         super().__init__(ch_in, ch_out, stride, shortcut, act=act, variant=variant)
#         self.block_index = block_index
#         self.block_input_attnres = block_input_attnres

#     @classmethod
#     def from_bottleneck(
#         cls,
#         block: BottleNeck,
#         block_index: int,
#         block_input_attnres: BlockInputAttnRes,
#     ) -> "AttnResBottleNeck":
#         ch_in = block.branch2a.conv.in_channels
#         ch_out = block.branch2a.conv.out_channels
#         stride = block.branch2b.conv.stride[0] if isinstance(block.branch2b.conv.stride, tuple) else block.branch2b.conv.stride
#         wrapped = cls(
#             ch_in=ch_in,
#             ch_out=ch_out,
#             stride=stride,
#             shortcut=block.shortcut,
#             act=_infer_act_name(block.act),
#             variant='b',
#             block_index=block_index,
#             block_input_attnres=block_input_attnres,
#         )
#         missing_keys, unexpected_keys = wrapped.load_state_dict(block.state_dict(), strict=False)
#         allowed_missing = {
#             'block_input_attnres.block_queries',
#             'block_input_attnres.score_adapter_norm.weight',
#             'block_input_attnres.score_adapter_up.weight',
#             'block_input_attnres.score_adapter_up.bias',
#             'block_input_attnres.score_adapter_down.weight',
#             'block_input_attnres.score_adapter_down.bias',
#             'block_input_attnres.score_adapter_gate.weight',
#             'block_input_attnres.score_adapter_gate.bias',
#             'block_input_attnres.score_norm.weight',
#         }
#         if set(missing_keys) - allowed_missing or unexpected_keys:
#             raise RuntimeError(
#                 f'AttnResBottleNeck 权重迁移失败: missing={missing_keys}, unexpected={unexpected_keys}'
#             )
#         return wrapped

#     def forward(self, x, history_bank: MemoryBank | None = None):
#         if history_bank is None or history_bank.num_states() == 0:
#             return super().forward(x)
#         if self.block_input_attnres is None:
#             raise ValueError("block_input_attnres 未初始化")

#         history_scores, history_values, history_block_indices, history_labels, history_diagnostics = history_bank.export_block_history()
#         z_l = self.block_input_attnres(
#             block_index=self.block_index,
#             history_score_features=history_scores,
#             history_value_features=history_values,
#             history_block_indices=history_block_indices,
#             history_labels=history_labels,
#             history_diagnostics=history_diagnostics,
#         )

#         main_out = self.branch2a(z_l)
#         main_out = self.branch2b(main_out)
#         main_out = self.branch2c(main_out)

#         residual_base = z_l if self.shortcut else self.short(z_l)
#         out = self.act(main_out + residual_base)
#         return out


# class AttnResStageWrapper(nn.Module):
#     """首版仅在单个 stage 内维护 block 级历史池。"""

#     def __init__(
#         self,
#         stage: nn.Module,
#         score_reduction: int = 4,
#         score_feature_mode: str = 'gap',
#         score_feature_adapter: str = 'none',
#         score_adapter_hidden_ratio: float = 1.0,
#         history_merge_mode: str = 'two_phase',
#         stage_index: int | None = None,
#         local_history_mode: str = 'explicit',
#         external_recent_stage_bias: float = 0.0,
#         log_weights: bool = False,
#         log_interval: int = 100,
#         log_path: str | None = None,
#         log_diagnostics: bool = False,
#         diagnostic_interval: int = 100,
#         diagnostic_path: str | None = None,
#     ):
#         super().__init__()
#         if not hasattr(stage, 'blocks') or len(stage.blocks) <= 1:
#             raise ValueError("AttnResStageWrapper 需要至少两个 blocks")

#         first_block = stage.blocks[0]
#         if not isinstance(first_block, BottleNeck):
#             raise TypeError("首版 AttnResStageWrapper 仅支持 BottleNeck stage")
#         if local_history_mode not in {'explicit', 'latest-only'}:
#             raise ValueError(f'不支持的 local_history_mode: {local_history_mode}')
#         if score_feature_mode not in {'gap', 'avgmax', 'saliency_pool', 'spatial_gap'}:
#             raise ValueError(f'不支持的 score_feature_mode: {score_feature_mode}')

#         stage_out_channels = first_block.branch2c.norm.num_features
#         self.channels = stage_out_channels
#         self.stage_index = stage_index
#         self.local_history_mode = local_history_mode
#         self.score_feature_mode = score_feature_mode
#         self.last_external_export_state: MemoryState | None = None
#         self.blocks = nn.ModuleList([first_block])
#         self.block_input_attnres = BlockInputAttnRes(
#             channels=stage_out_channels,
#             num_blocks=len(stage.blocks) - 1,
#             score_reduction=score_reduction,
#             score_feature_adapter=score_feature_adapter,
#             score_adapter_hidden_ratio=score_adapter_hidden_ratio,
#             stage_name=f'stage{stage_index}' if stage_index is not None else 'stage',
#             stage_index=stage_index,
#             log_weights=log_weights,
#             log_interval=log_interval,
#             log_path=log_path,
#             log_diagnostics=log_diagnostics,
#             diagnostic_interval=diagnostic_interval,
#             diagnostic_path=diagnostic_path,
#             external_recent_stage_bias=external_recent_stage_bias,
#             history_merge_mode=history_merge_mode,
#         )

#         for block_index, block in enumerate(stage.blocks[1:]):
#             if not isinstance(block, BottleNeck):
#                 raise TypeError("首版 history-only AttnRes 仅支持 BottleNeck blocks")
#             self.blocks.append(
#                 AttnResBottleNeck.from_bottleneck(
#                     block=block,
#                     block_index=block_index,
#                     block_input_attnres=self.block_input_attnres,
#                 )
#             )

#     def _make_history_state(self, x: torch.Tensor, block_index: int) -> MemoryState:
#         score_feature = _build_score_feature(x, self.score_feature_mode)
#         source_stages = (self.stage_index,) if self.stage_index is not None else tuple()
#         return MemoryState(
#             feature=x,
#             source_stages=source_stages,
#             label=f'stage{self.stage_index}_block{block_index}' if self.stage_index is not None else f'block{block_index}',
#             score_feature=score_feature,
#             value_feature=x,
#             block_index=block_index,
#             diagnostic_payload={
#                 'memory_type': 'local',
#                 'source_stage_index': int(self.stage_index) if self.stage_index is not None else None,
#                 'local_block_index': int(block_index),
#                 'score_feature_mode': self.score_feature_mode,
#                 'alignment': {
#                     'target_hw': list(x.shape[-2:]),
#                     'aligned_feature_rms': _tensor_rms_stats(x),
#                     'aligned_score_feature_rms': _tensor_rms_stats(score_feature),
#                     'aligned_gap_rms': _tensor_rms_stats(score_feature) if score_feature.dim() == 2 else None,
#                 },
#             },
#         )

#     def _make_partial_summary_state(self, local_states: list[MemoryState]) -> MemoryState | None:
#         if not local_states:
#             return None

#         summary_feature = torch.zeros_like(local_states[0].feature)
#         local_block_indices: list[int] = []
#         local_labels: list[str] = []
#         for state in local_states:
#             if tuple(state.feature.shape) != tuple(summary_feature.shape):
#                 raise ValueError('partial summary 仅支持同形状 local states')
#             summary_feature = summary_feature + state.feature
#             if state.block_index is not None:
#                 local_block_indices.append(int(state.block_index))
#             local_labels.append(state.label)

#         score_feature = _build_score_feature(summary_feature, self.score_feature_mode)
#         source_stages = (self.stage_index,) if self.stage_index is not None else tuple()
#         last_block_index = local_block_indices[-1] if local_block_indices else len(local_states) - 1
#         return MemoryState(
#             feature=summary_feature,
#             source_stages=source_stages,
#             label=(
#                 f'stage{self.stage_index}_partial_block{last_block_index}'
#                 if self.stage_index is not None else f'partial_block{last_block_index}'
#             ),
#             score_feature=score_feature,
#             value_feature=summary_feature,
#             block_index=last_block_index,
#             diagnostic_payload={
#                 'memory_type': 'local_partial_summary',
#                 'source_stage_index': int(self.stage_index) if self.stage_index is not None else None,
#                 'partial_block_end_index': int(last_block_index),
#                 'num_local_blocks_aggregated': len(local_states),
#                 'local_block_indices': local_block_indices,
#                 'local_labels': local_labels,
#                 'score_feature_mode': self.score_feature_mode,
#                 'alignment': {
#                     'target_hw': list(summary_feature.shape[-2:]),
#                     'aligned_feature_rms': _tensor_rms_stats(summary_feature),
#                     'aligned_score_feature_rms': _tensor_rms_stats(score_feature),
#                     'aligned_gap_rms': _tensor_rms_stats(score_feature) if score_feature.dim() == 2 else None,
#                 },
#             },
#         )

#     def _prepare_external_memory_state(
#         self,
#         state: MemoryState,
#         target_hw: tuple[int, int],
#         block_index: int,
#     ) -> MemoryState:
#         feature = state.feature
#         pre_align_gap = F.adaptive_avg_pool2d(feature, 1).flatten(1)
#         pre_align_score_feature = _build_score_feature(feature, self.score_feature_mode)
#         if feature.shape[-2:] != target_hw:
#             feature = F.adaptive_avg_pool2d(feature, target_hw)
#         score_feature = _build_score_feature(feature, self.score_feature_mode)
#         diagnostic_payload = dict(state.diagnostic_payload or {})
#         diagnostic_payload['score_feature_mode'] = self.score_feature_mode
#         diagnostic_payload['alignment'] = {
#             'target_hw': list(target_hw),
#             'aligned_feature_rms': _tensor_rms_stats(feature),
#             'aligned_score_feature_rms': _tensor_rms_stats(score_feature),
#             'aligned_gap_rms': _tensor_rms_stats(score_feature) if score_feature.dim() == 2 else None,
#             'pre_align_vs_aligned_score_cosine': _tensor_cosine_stats(pre_align_score_feature, score_feature),
#             'pre_align_vs_aligned_gap_cosine': _tensor_cosine_stats(pre_align_gap, score_feature) if score_feature.dim() == 2 else None,
#         }
#         return MemoryState(
#             feature=feature,
#             source_stages=state.source_stages,
#             label=state.label,
#             score_feature=score_feature,
#             value_feature=feature,
#             block_index=block_index,
#             diagnostic_payload=diagnostic_payload,
#         )

#     def _select_local_states(self, local_states: list[MemoryState]) -> list[MemoryState]:
#         if self.local_history_mode == 'latest-only':
#             partial_summary = self._make_partial_summary_state(local_states)
#             return [partial_summary] if partial_summary is not None else []
#         return local_states

#     def _build_iteration_history_bank(
#         self,
#         external_states: list[MemoryState],
#         local_states: list[MemoryState],
#     ) -> MemoryBank:
#         history_bank = MemoryBank(channels=self.channels)
#         history_bank.extend(external_states)
#         history_bank.extend(self._select_local_states(local_states))
#         return history_bank

#     def _build_external_export_state(self, local_states: list[MemoryState]) -> MemoryState | None:
#         partial_summary = self._make_partial_summary_state(local_states)
#         if partial_summary is None:
#             return None

#         diagnostic_payload = dict(partial_summary.diagnostic_payload or {})
#         diagnostic_payload['memory_type'] = 'stage_partial_summary_export'
#         diagnostic_payload['export_granularity'] = 'stage_partial_summary'
#         return MemoryState(
#             feature=partial_summary.feature,
#             source_stages=partial_summary.source_stages,
#             label=partial_summary.label,
#             score_feature=partial_summary.score_feature,
#             value_feature=partial_summary.value_feature,
#             block_index=partial_summary.block_index,
#             diagnostic_payload=diagnostic_payload,
#         )

#     def forward(self, x, external_memory_bank: MemoryBank | None = None):
#         self.last_external_export_state = None
#         external_states: list[MemoryState] = []
#         local_states: list[MemoryState] = []

#         out = self.blocks[0](x)
#         if external_memory_bank is not None:
#             for external_index, state in enumerate(external_memory_bank.states):
#                 prepared_state = self._prepare_external_memory_state(
#                     state,
#                     target_hw=tuple(out.shape[-2:]),
#                     block_index=-(external_index + 1),
#                 )
#                 external_states.append(prepared_state)
#         local_states.append(self._make_history_state(out, 0))

#         for block_index, block in enumerate(self.blocks[1:], start=1):
#             history_bank = self._build_iteration_history_bank(external_states, local_states)
#             out = block(out, history_bank)
#             local_states.append(self._make_history_state(out, block_index))

#         self.last_external_export_state = self._build_external_export_state(local_states)
#         return out


# def _load_attnres_backbone_state(module: nn.Module, state: dict) -> None:
#     missing_keys, unexpected_keys = module.load_state_dict(state, strict=False)
#     allowed_missing_prefixes = (
#         'block_input_attnres.',
#         'attnres_external_memory_adapters.',
#     )
#     invalid_missing = [
#         key for key in missing_keys
#         if not any(prefix in key for prefix in allowed_missing_prefixes)
#     ]
#     if invalid_missing or unexpected_keys:
#         raise RuntimeError(
#             'PResNet_attnres 权重加载失败: '
#             f'missing={invalid_missing}, unexpected={unexpected_keys}'
#         )


# def _resolve_stage_block_ctor(
#     stage_index: int,
#     base_block: nn.Module,
#     wt_enabled_stages: set[int],
#     wt_levels_per_stage,
# ):
#     if stage_index not in wt_enabled_stages:
#         return base_block

#     wt_levels = 0 if wt_levels_per_stage is None else wt_levels_per_stage[stage_index]
#     block_ctor = partial(BottleNeckWithWT1, wt_levels=wt_levels)
#     block_ctor.expansion = BottleNeckWithWT1.expansion
#     return block_ctor


# def _build_presnet_stage(
#     stage_index: int,
#     ch_in: int,
#     ch_out: int,
#     block_count: int,
#     base_block,
#     act: str,
#     variant: str,
#     wt_enabled_stages: set[int],
#     wt_levels_per_stage,
# ) -> nn.Module:
#     block_ctor = _resolve_stage_block_ctor(
#         stage_index=stage_index,
#         base_block=base_block,
#         wt_enabled_stages=wt_enabled_stages,
#         wt_levels_per_stage=wt_levels_per_stage,
#     )
#     return Blocks(
#         block_ctor,
#         ch_in,
#         ch_out,
#         block_count,
#         stage_index + 2,
#         act=act,
#         variant=variant,
#     )


# def _maybe_wrap_attnres_stage(
#     stage: nn.Module,
#     stage_index: int,
#     target_attnres_stages: set[int],
#     score_reduction: int,
#     score_feature_mode: str,
#     score_feature_adapter: str,
#     score_adapter_hidden_ratio: float,
#     history_merge_mode: str,
#     local_history_mode: str,
#     external_recent_stage_bias: float,
#     log_weights: bool,
#     log_interval: int,
#     log_path: str | None,
#     log_diagnostics: bool,
#     diagnostic_interval: int,
#     diagnostic_path: str | None,
# ) -> nn.Module:
#     if stage_index not in target_attnres_stages or not hasattr(stage, 'blocks') or len(stage.blocks) <= 1:
#         return stage
#     return AttnResStageWrapper(
#         stage=stage,
#         score_reduction=score_reduction,
#         score_feature_mode=score_feature_mode,
#         score_feature_adapter=score_feature_adapter,
#         score_adapter_hidden_ratio=score_adapter_hidden_ratio,
#         history_merge_mode=history_merge_mode,
#         stage_index=stage_index,
#         local_history_mode=local_history_mode,
#         external_recent_stage_bias=external_recent_stage_bias,
#         log_weights=log_weights,
#         log_interval=log_interval,
#         log_path=log_path,
#         log_diagnostics=log_diagnostics,
#         diagnostic_interval=diagnostic_interval,
#         diagnostic_path=diagnostic_path,
#     ) 
# """

class BottleNeckWithWT(nn.Module):
    expansion = 4

    def __init__(self, ch_in, ch_out, stride, shortcut, act='relu', variant='b', wt_levels=0):
        super().__init__()

        if variant == 'a':
            stride1, stride2 = stride, 1
        else:
            stride1, stride2 = 1, stride

        width = ch_out

        self.branch2a = ConvNormLayer(ch_in, width, 1, stride1, act=act)
        # 用 WTConv2d 替换原 3x3 ConvNormLayer(width, width, 3, stride2)
        self.branch2b = nn.Sequential(
            WTConv2d(width, width, kernel_size=3, stride=stride2, bias=False, wt_levels=wt_levels),
            nn.BatchNorm2d(width),
            get_activation(act) if act is not None else nn.Identity()
        ) 
       
        self.branch2c = ConvNormLayer(width, ch_out * self.expansion, 1, 1)

        self.shortcut = shortcut
        if not shortcut:
            if variant == 'd' and stride == 2:
                self.short = nn.Sequential(OrderedDict([
                    ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                    ('conv', ConvNormLayer(ch_in, ch_out * self.expansion, 1, 1))
                ]))
            else:
                self.short = ConvNormLayer(ch_in, ch_out * self.expansion, 1, stride)

        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        out = self.branch2a(x)
        out = self.branch2b(out)
        out = self.branch2c(out)

        if self.shortcut:
            short = x
        else:
            short = self.short(x)

        out = out + short
        out = self.act(out)
        return out

class Downsample(nn.Module):
    """
        下采样辅助模块。

    """

    def __init__(self, in_chs, out_chs, stride=1, dilation=1):
        super().__init__()
        avg_stride = stride if dilation == 1 else 1
        if stride > 1 or dilation > 1:
            avg_pool_fn = AvgPool2dSame if avg_stride == 1 and dilation > 1 else nn.AvgPool2d
            self.pool = avg_pool_fn(2, avg_stride, ceil_mode=True, count_include_pad=False)
        else:
            self.pool = nn.Identity()

        if in_chs != out_chs:
            self.conv = create_conv2d(in_chs, out_chs, 1, stride=1)
        else:
            self.conv = nn.Identity()

    def forward(self, x):
        x = self.pool(x)
        x = self.conv(x)
        return x


class WTConvNeXtBlock(nn.Module):
    """
        WTConvNeXt 基本块（Wavelet + ConvNeXt 风格）。
    """

    def __init__(
            self,
            in_chs: int,
            out_chs: Optional[int] = None,
            kernel_size: int = 3,
            stride: int = 1,
            dilation: Union[int, Tuple[int, int]] = (1, 1),
            mlp_ratio: float = 2.0,
            conv_bias: bool = True,
            use_grn: bool = False,
            ls_init_value: Optional[float] = 1e-3,
            act_layer: Union[str, Callable] = 'gelu',
            norm_layer: Optional[Callable] = None,
            drop_path: float = 0.,
            wt_levels: int = 0,
    ):
        super().__init__()
        out_chs = out_chs or in_chs
        dilation = to_ntuple(2)(dilation)
        act_layer = get_act_layer(act_layer)
        if not norm_layer:
            norm_layer = LayerNorm2d
        # reduce compute: use a pointwise bottleneck around the WT depthwise conv
        bottleneck_ratio = 8  # increase ratio -> smaller bottleneck -> fewer params
        bottleneck_channels = max(1, out_chs // bottleneck_ratio)

        # pointwise reduce -> WT depthwise on reduced channels -> pointwise expand
        self.pw_down = nn.Conv2d(in_chs, bottleneck_channels, kernel_size=1, bias=conv_bias)
        self.conv_dw = WTConv2d(
            bottleneck_channels,
            bottleneck_channels,
            kernel_size=kernel_size,
            stride=stride,
            bias=conv_bias,
            wt_levels=wt_levels,
        )
        self.pw_up = nn.Conv2d(bottleneck_channels, out_chs, kernel_size=1, bias=conv_bias)

        # normalization & small mlp (kept lightweight)
        self.norm = norm_layer(out_chs)
        self.mlp_conv = nn.Sequential(nn.GELU())
        self.gamma = nn.Parameter(ls_init_value * torch.ones(out_chs)) if ls_init_value is not None else None

        if in_chs != out_chs or stride != 1 or dilation[0] != dilation[1]:
            self.shortcut = Downsample(in_chs, out_chs, stride=stride, dilation=dilation[0])
        else:
            self.shortcut = nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x: torch.Tensor):
        shortcut = x
        x = self.pw_down(x)
        x = self.conv_dw(x)
        x = self.pw_up(x)
        x = self.norm(x)
        x = self.mlp_conv(x)
        x = self.drop_path(x) + self.shortcut(shortcut)
        return x


class EffectiveSELayer(nn.Module):
    def __init__(self, channels, act='hardsigmoid'):
        super().__init__()
        self.norm = nn.BatchNorm2d(channels)
        self.fc = nn.Conv2d(channels, channels, kernel_size=1, padding=0)
        self.act = get_activation(act)

    def forward(self, x: torch.Tensor):
        x = self.norm(x)
        x_se = x.mean((2, 3), keepdim=True)
        x_se = self.fc(x_se)
        x_se = self.act(x_se)
        return x * x_se


class BottleNeckWithWT1(nn.Module):
    expansion = 4

    def __init__(self, ch_in, ch_out, stride, shortcut=False, act='relu', variant='b', wt_levels=0):
        super().__init__()

        if variant == 'a':
            stride1, stride2 = stride, 1
        else:
            stride1, stride2 = 1, stride
        ch_mid = (ch_in + ch_out) // 2
        # 使用 CSP 风格的分支：把中间通道 ch_mid 分为两路，每路宽度为 ch_mid//2
        width = ch_mid
        self.branch2a = ConvNormLayer(ch_in, width // 2, 1, stride1, act=act)
        # 用 WTConvNeXtBlock 处理一半通道
        self.branch2b = WTConvNeXtBlock(width // 2, width // 2, stride=stride2, wt_levels=wt_levels)
        # 将分支的输出保持为 width//2，以便与 shortcut 拼接恢复到 width
        #self.branch2c = ConvNormLayer(width // 2, width // 2, 1, 1)
        # conv3 用于将 concat 后的 width 通道投影到最终的 ch_out * expansion
        self.conv3 = ConvNormLayer(width, ch_out * self.expansion, 1, 1, act=act)
        self.shortcut = shortcut
        # always create a `short` mapping that produces width//2 channels
        # this avoids cases where `shortcut=True` leads to identity `x` with
        # mismatched channels when concatenating branches (causing SE mismatch).
        if (variant == 'd') and stride == 2:
            self.short = nn.Sequential(OrderedDict([
                ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                ('conv', ConvNormLayer(ch_in, width // 2, 1, 1))
            ]))
        else:
            self.short = ConvNormLayer(ch_in, width // 2, 1, stride)
        self.attn = EffectiveSELayer(width, act='hardsigmoid')
        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        #out = self.conv_down(x)
        out = self.branch2a(x)
        out = self.branch2b(out)
        #out = self.branch2c(out)
        # always use the `short` mapping to guarantee matching channels
        short = self.short(x)
        out = torch.concat([out, short], dim=1)
        out = self.attn(out)
        out = self.conv3(out)
        return out
class BottleNeckWithFFT(nn.Module):
    expansion = 4

    def __init__(self, ch_in, ch_out, stride, shortcut=False, act='relu', variant='b', wt_levels=0):
        super().__init__()

        if variant == 'a':
            stride1, stride2 = stride, 1
        else:
            stride1, stride2 = 1, stride
        ch_mid = (ch_in + ch_out) // 2
        # 使用 CSP 风格的分支：把中间通道 ch_mid 分为两路，每路宽度为 ch_mid//2
        width = ch_mid
        self.branch2a = ConvNormLayer(ch_in, width // 2, 1, stride1, act=act)
        # 用 WTConvNeXtBlock 处理一半通道
        self.branch2b = WTConvNeXtBlock(width // 2, width // 2, stride=stride2, wt_levels=wt_levels)
        # 将分支的输出保持为 width//2，以便与 shortcut 拼接恢复到 width
        #self.branch2c = ConvNormLayer(width // 2, width // 2, 1, 1)
        # conv3 用于将 concat 后的 width 通道投影到最终的 ch_out * expansion
        self.conv3 = ConvNormLayer(width, ch_out * self.expansion, 1, 1, act=act)
        self.shortcut = shortcut
        # always create a `short` mapping that produces width//2 channels
        # this avoids cases where `shortcut=True` leads to identity `x` with
        # mismatched channels when concatenating branches (causing SE mismatch).
        if (variant == 'd') and stride == 2:
            self.short = nn.Sequential(OrderedDict([
                ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                ('conv', ConvNormLayer(ch_in, width // 2, 1, 1))
            ]))
        else:
            self.short = ConvNormLayer(ch_in, width // 2, 1, stride)
        self.attn = EffectiveSELayer(width, act='hardsigmoid')
        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        #out = self.conv_down(x)
        out = self.branch2a(x)
        out = self.branch2b(out)
        #out = self.branch2c(out)
        # always use the `short` mapping to guarantee matching channels
        short = self.short(x)
        out = torch.concat([out, short], dim=1)
        out = self.attn(out)
        out = self.conv3(out)
        return out
class Blocks(nn.Module):
   
    def __init__(self, block, ch_in, ch_out, count, stage_num, act='relu', variant='b', use_wt=False, wt_levels=0):
        super().__init__()

        self.blocks = nn.ModuleList()
        for i in range(count):
            self.blocks.append(
                block(
                    ch_in,
                    ch_out,
                    stride=2 if i == 0 and stage_num != 2 else 1,#stage2 的第一块不下采样，其它 stage 的第一块下采样
                    shortcut=False if i == 0 else True,
                    variant=variant,
                    act=act,
                )
            )

            if i == 0:
                ch_in = ch_out * block.expansion

    def forward(self, x):
        out = x
        for block in self.blocks:
            out = block(out)
        return out

'''
对ResNet的魔改，命名为presnet，其主要修改包含两个方向:
第一，把开始阶段的7x7卷积改为三组3x3卷积，通过调整步长使得输出shape与原来的7x7保持一致。
第二，把resnetblock中1x1，步长为2的池化模块替换为步长为2的全局池化，然后1x1调整通道数。
'''
@register()
class PResNet(nn.Module):
    # MODIFIED: added `use_wt`, `wt_levels`, `wt_type` args to enable wavelet convs
    def __init__(
        self,
        depth,
        variant='d',
        num_stages=4,
        return_idx=[0, 1, 2, 3],
        act='relu',
        freeze_at=-1,
        freeze_norm=True,
        pretrained=False,
        local_model_dir='weights/resnets',
        
        ):
        super().__init__()

        block_nums = ResNet_cfg[depth]#根据 depth 参数选择每个 stage 的重复次数
        ch_in = 64
        if variant in ['c', 'd']:
            conv_def = [
                [3, ch_in // 2, 3, 2, "conv1_1"],#用三组 3x3 卷积构成 stem stride=2 实现下采样
                [ch_in // 2, ch_in // 2, 3, 1, "conv1_2"],
                [ch_in // 2, ch_in, 3, 1, "conv1_3"],
            ]
        else:#否则使用传统单个 7x7 卷积v
            conv_def = [[3, ch_in, 7, 2, "conv1_1"]]

        
        self.conv1 = nn.Sequential(OrderedDict([#通过列表推导构造  此处卷积未输出尺度特征到fpn，浅层特征提取
            (name, ConvNormLayer(cin, cout, k, s, act=act)) for cin, cout, k, s, name in conv_def
        ]))

        # 每个 stage 的基准输出通道（未乘 expansion）
        # 说明：这些值表示每个 stage 中残差块的基准通道数（对应 ResNet 的 64/128/256/512）。
        ch_out_list = [64, 128, 256, 512]

        # 根据 depth 决定使用哪种块：深层网络（>=50）使用瓶颈块（BottleNeck），
        # 浅层网络使用 BasicBlock。BottleNeck.expansion==4 会使实际输出通道数变为基准的 4 倍。
        block = BottleNeck if depth >= 50 else BasicBlock

        # 实际每个 stage 的输出通道数（考虑 block.expansion）
        # 例如对于 BottleNeck（expansion=4），基准 64 -> 实际 256；这对后续 FPN 或特征拼接很重要。
        _out_channels = [block.expansion * v for v in ch_out_list]

        # 对应每个 stage 的输出步幅（相对于输入图像的下采样倍数）
        # 例如第一阶段输出为 stride 4，接着是 8、16、32，这用于计算特征图尺寸与后续上采样/定位。
        _out_strides = [4, 8, 16, 32]

   

        self.res_layers = nn.ModuleList()
        wt_levels_per_stage = None  # 全启用（示例）
        wt_enabled_stages =set()  ###{0} {0, 1} # numpy-style stage indices (0-based in loop)选择使用

        for i in range(num_stages):
            stage_num = i + 2
            out_ch = ch_out_list[i]
            if i in wt_enabled_stages:
                # 使用 BottleNeckWithWT：通过 partial 预绑定 wt_levels 参数，
                # 使 Blocks 内部不需要再额外传递 wt_levels
                block_ctor = partial(BottleNeckWithWT1, wt_levels=wt_levels_per_stage[i])
            # 同上，为 partial 补上 expansion 属性，避免 Blocks 读取时报错
                block_ctor.expansion = BottleNeckWithWT1.expansion
                self.res_layers.append(
                    Blocks(block_ctor, ch_in, out_ch, block_nums[i], stage_num, act=act, variant=variant)
                )
            else:
                self.res_layers.append(
                    Blocks(BottleNeck, ch_in, out_ch, block_nums[i], stage_num, act=act, variant=variant)
                )
            ch_in = _out_channels[i]
        

        self.return_idx = return_idx
        self.out_channels = [_out_channels[_i] for _i in return_idx]
        self.out_strides = [_out_strides[_i] for _i in return_idx]

        if freeze_at >= 0:
            self._freeze_parameters(self.conv1)
            for i in range(min(freeze_at, num_stages)):
                self._freeze_parameters(self.res_layers[i])

        if freeze_norm:
            self._freeze_norm(self)

        if pretrained:
            model_path = local_model_dir + local_weights[depth]
            if os.path.exists(model_path):
                state = torch.load(model_path, map_location='cpu')
                print(f"Loaded PResNet{depth} from local file@{model_path}.")
            else:
                if isinstance(pretrained, bool) or 'http' in pretrained:
                    state = torch.hub.load_state_dict_from_url(donwload_url[depth], map_location='cpu', model_dir=local_model_dir)
                else:
                    state = torch.load(pretrained, map_location='cpu')
            self.load_state_dict(state)
            print(f'Load PResNet{depth} state_dict')

    def _freeze_parameters(self, m: nn.Module):
        for p in m.parameters():
            p.requires_grad = False

    def _freeze_norm(self, m: nn.Module):
        if isinstance(m, nn.BatchNorm2d):
            m = FrozenBatchNorm2d(m.num_features)
        else:
            for name, child in m.named_children():
                _child = self._freeze_norm(child)
                if _child is not child:
                    setattr(m, name, _child)
        return m

    def forward(self, x):
        conv1 = self.conv1(x)
        x = F.max_pool2d(conv1, kernel_size=3, stride=2, padding=1)
        outs = []
        for idx, stage in enumerate(self.res_layers):
            x = stage(x)
            if idx in self.return_idx:
                outs.append(x)
        return outs



# @register()
# class PResNet_attnres(nn.Module):
#     # MODIFIED: added `use_wt`, `wt_levels`, `wt_type` args to enable wavelet convs
#     def __init__(
#         self,
#         depth,
#         variant='d',
#         num_stages=4,
#         return_idx=[0, 1, 2, 3],
#         act='relu',
#         freeze_at=-1,
#         freeze_norm=True,
#         pretrained=False,
#         local_model_dir='weights/resnets',
#         attnres_stages=(3,),
#         attnres_score_reduction=4,
#         attnres_score_feature_mode='gap',
#         attnres_score_feature_adapter='none',
#         attnres_score_adapter_hidden_ratio=1.0,
#         attnres_history_merge_mode='two_phase',
#         attnres_cross_stage_memory=False,
#         attnres_local_history_mode='explicit',
#         attnres_external_recent_stages=0,
#         attnres_external_memory_granularity='stage_output',
#         attnres_external_recent_stage_bias=0.0,
#         attnres_external_recent_stage_bias_stages=(3,),
#         attnres_log_weights=False,
#         attnres_log_interval=100,
#         attnres_log_path=None,
#         attnres_log_diagnostics=False,
#         attnres_diagnostic_interval=100,
#         attnres_diagnostic_path=None,
#         ):
#         super().__init__()

#         block_nums = ResNet_cfg[depth]#根据 depth 参数选择每个 stage 的重复次数
#         ch_in = 64
#         if variant in ['c', 'd']:
#             conv_def = [
#                 [3, ch_in // 2, 3, 2, "conv1_1"],#用三组 3x3 卷积构成 stem stride=2 实现下采样
#                 [ch_in // 2, ch_in // 2, 3, 1, "conv1_2"],
#                 [ch_in // 2, ch_in, 3, 1, "conv1_3"],
#             ]
#         else:#否则使用传统单个 7x7 卷积v
#             conv_def = [[3, ch_in, 7, 2, "conv1_1"]]

        
#         self.conv1 = nn.Sequential(OrderedDict([#通过列表推导构造  此处卷积未输出尺度特征到fpn，浅层特征提取
#             (name, ConvNormLayer(cin, cout, k, s, act=act)) for cin, cout, k, s, name in conv_def
#         ]))

#         # 每个 stage 的基准输出通道（未乘 expansion）
#         # 说明：这些值表示每个 stage 中残差块的基准通道数（对应 ResNet 的 64/128/256/512）。
#         ch_out_list = [64, 128, 256, 512]

#         # 根据 depth 决定使用哪种块：深层网络（>=50）使用瓶颈块（BottleNeck），
#         # 浅层网络使用 BasicBlock。BottleNeck.expansion==4 会使实际输出通道数变为基准的 4 倍。
#         block = BottleNeck if depth >= 50 else BasicBlock

#         # 实际每个 stage 的输出通道数（考虑 block.expansion）
#         # 例如对于 BottleNeck（expansion=4），基准 64 -> 实际 256；这对后续 FPN 或特征拼接很重要。
#         _out_channels = [block.expansion * v for v in ch_out_list]

#         # 对应每个 stage 的输出步幅（相对于输入图像的下采样倍数）
#         # 例如第一阶段输出为 stride 4，接着是 8、16、32，这用于计算特征图尺寸与后续上采样/定位。
#         _out_strides = [4, 8, 16, 32]

   

#         self.res_layers = nn.ModuleList()
#         wt_levels_per_stage = None  # 全启用（示例）
#         wt_enabled_stages =set()  ###{0} {0, 1} # numpy-style stage indices (0-based in loop)选择使用
#         self.attnres_cross_stage_memory = bool(attnres_cross_stage_memory)
#         if attnres_history_merge_mode not in {'one_softmax', 'two_phase'}:
#             raise ValueError(
#                 f'不支持的 attnres_history_merge_mode: {attnres_history_merge_mode}'
#             )
#         self.attnres_history_merge_mode = attnres_history_merge_mode
#         self.attnres_local_history_mode = attnres_local_history_mode
#         self.attnres_external_recent_stages = max(0, int(attnres_external_recent_stages))
#         if attnres_external_memory_granularity not in {'stage_output', 'stage_partial_summary'}:
#             raise ValueError(
#                 f'不支持的 attnres_external_memory_granularity: {attnres_external_memory_granularity}'
#             )
#         self.attnres_external_memory_granularity = attnres_external_memory_granularity
#         attnres_stage_candidates = sorted({int(stage_idx) for stage_idx in attnres_stages})
#         if any(stage_idx < 0 or stage_idx >= num_stages for stage_idx in attnres_stage_candidates):
#             raise ValueError(f'attnres_stages 越界: {attnres_stage_candidates}')
#         bias_stage_candidates = sorted({int(stage_idx) for stage_idx in attnres_external_recent_stage_bias_stages})
#         if any(stage_idx < 0 or stage_idx >= num_stages for stage_idx in bias_stage_candidates):
#             raise ValueError(f'attnres_external_recent_stage_bias_stages 越界: {bias_stage_candidates}')
#         self.attnres_stage_indices = tuple(attnres_stage_candidates)
#         self.attnres_stage_index_set = set(self.attnres_stage_indices)
#         self.attnres_external_recent_stage_bias = float(attnres_external_recent_stage_bias)
#         self.attnres_external_recent_stage_bias_stage_set = set(bias_stage_candidates)
#         self.attnres_external_memory_adapters = nn.ModuleDict()
#         if self.attnres_cross_stage_memory:
#             for target_stage_index in self.attnres_stage_indices:
#                 target_channels = _out_channels[target_stage_index]
#                 for source_stage_index in self._allowed_external_source_stage_indices(target_stage_index):
#                     source_channels = _out_channels[source_stage_index]
#                     self.attnres_external_memory_adapters[
#                         self._external_memory_adapter_key(target_stage_index, source_stage_index)
#                     ] = ConvNormLayer(
#                         source_channels,
#                         target_channels,
#                         1,
#                         1,
#                         act=None,
#                     )

#         for i in range(num_stages):
#             out_ch = ch_out_list[i]
#             stage = _build_presnet_stage(
#                 stage_index=i,
#                 ch_in=ch_in,
#                 ch_out=out_ch,
#                 block_count=block_nums[i],
#                 base_block=block,
#                 act=act,
#                 variant=variant,
#                 wt_enabled_stages=wt_enabled_stages,
#                 wt_levels_per_stage=wt_levels_per_stage,
#             )
#             stage = _maybe_wrap_attnres_stage(
#                 stage=stage,
#                 stage_index=i,
#                 target_attnres_stages=self.attnres_stage_index_set,
#                 score_reduction=attnres_score_reduction,
#                 score_feature_mode=attnres_score_feature_mode,
#                 score_feature_adapter=attnres_score_feature_adapter,
#                 score_adapter_hidden_ratio=attnres_score_adapter_hidden_ratio,
#                 history_merge_mode=self.attnres_history_merge_mode,
#                 local_history_mode=self.attnres_local_history_mode,
#                 external_recent_stage_bias=(
#                     self.attnres_external_recent_stage_bias
#                     if i in self.attnres_external_recent_stage_bias_stage_set else 0.0
#                 ),
#                 log_weights=attnres_log_weights,
#                 log_interval=attnres_log_interval,
#                 log_path=attnres_log_path,
#                 log_diagnostics=attnres_log_diagnostics,
#                 diagnostic_interval=attnres_diagnostic_interval,
#                 diagnostic_path=attnres_diagnostic_path,
#             )

#             self.res_layers.append(stage)
#             ch_in = _out_channels[i]
        

#         self.return_idx = return_idx
#         self.out_channels = [_out_channels[_i] for _i in return_idx]
#         self.out_strides = [_out_strides[_i] for _i in return_idx]

#         if freeze_at >= 0:
#             self._freeze_parameters(self.conv1)
#             for i in range(min(freeze_at, num_stages)):
#                 self._freeze_parameters(self.res_layers[i])

#         if freeze_norm:
#             self._freeze_norm(self)

#         if pretrained:
#             model_path = local_model_dir + local_weights[depth]
#             if os.path.exists(model_path):
#                 state = torch.load(model_path, map_location='cpu')
#                 print(f"Loaded PResNet{depth} from local file@{model_path}.")
#             else:
#                 if isinstance(pretrained, bool) or 'http' in pretrained:
#                     state = torch.hub.load_state_dict_from_url(donwload_url[depth], map_location='cpu', model_dir=local_model_dir)
#                 else:
#                     state = torch.load(pretrained, map_location='cpu')
#             _load_attnres_backbone_state(self, state)
#             print(f'Load PResNet{depth} state_dict')

#     def _freeze_parameters(self, m: nn.Module):
#         for p in m.parameters():
#             p.requires_grad = False

#     def _freeze_norm(self, m: nn.Module):
#         if isinstance(m, nn.BatchNorm2d):
#             m = FrozenBatchNorm2d(m.num_features)
#         else:
#             for name, child in m.named_children():
#                 _child = self._freeze_norm(child)
#                 if _child is not child:
#                     setattr(m, name, _child)
#         return m

#     @staticmethod
#     def _external_memory_adapter_key(target_stage_index: int, source_stage_index: int) -> str:
#         return f'{target_stage_index}_{source_stage_index}'

#     def _allowed_external_source_stage_indices(self, target_stage_index: int) -> tuple[int, ...]:
#         source_stage_indices = list(range(target_stage_index))
#         if self.attnres_external_recent_stages > 0:
#             source_stage_indices = source_stage_indices[-self.attnres_external_recent_stages:]
#         return tuple(source_stage_indices)

#     def _build_external_memory_bank(
#         self,
#         target_stage_index: int,
#         prior_stage_outputs: list[torch.Tensor | MemoryState],
#     ) -> MemoryBank | None:
#         if not self.attnres_cross_stage_memory or target_stage_index not in self.attnres_stage_index_set or not prior_stage_outputs:
#             return None

#         target_stage = self.res_layers[target_stage_index]
#         if not isinstance(target_stage, AttnResStageWrapper):
#             return None

#         memory_bank = MemoryBank(channels=target_stage.channels)
#         allowed_source_stage_indices = set(self._allowed_external_source_stage_indices(target_stage_index))
#         for source_stage_index, source in enumerate(prior_stage_outputs):
#             if source_stage_index not in allowed_source_stage_indices:
#                 continue
#             adapter_key = self._external_memory_adapter_key(target_stage_index, source_stage_index)
#             if adapter_key not in self.attnres_external_memory_adapters:
#                 continue
#             source_label = f'stage{source_stage_index}_output'
#             source_block_index = None
#             source_diagnostic_payload: dict | None = None
#             if isinstance(source, MemoryState):
#                 feature = source.feature
#                 source_label = source.label
#                 source_block_index = source.block_index
#                 source_diagnostic_payload = dict(source.diagnostic_payload or {})
#             else:
#                 feature = source
#             adapter = self.attnres_external_memory_adapters[adapter_key]
#             conv_feature = adapter.conv(feature)
#             projected = adapter(feature)
#             raw_gap = F.adaptive_avg_pool2d(feature, 1).flatten(1)
#             conv_gap = F.adaptive_avg_pool2d(conv_feature, 1).flatten(1)
#             projected_gap = F.adaptive_avg_pool2d(projected, 1).flatten(1)
#             diagnostic_payload = {
#                 'memory_type': 'external',
#                 'source_stage_index': int(source_stage_index),
#                 'target_stage_index': int(target_stage_index),
#                 'external_source_granularity': self.attnres_external_memory_granularity,
#                 'external_source_memory_type': None if source_diagnostic_payload is None else source_diagnostic_payload.get('memory_type'),
#                 'adapter': {
#                     'input_hw': list(feature.shape[-2:]),
#                     'raw_feature_rms': _tensor_rms_stats(feature),
#                     'raw_gap_rms': _tensor_rms_stats(raw_gap),
#                     'conv_feature_rms': _tensor_rms_stats(conv_feature),
#                     'conv_gap_rms': _tensor_rms_stats(conv_gap),
#                     'post_bn_feature_rms': _tensor_rms_stats(projected),
#                     'post_bn_gap_rms': _tensor_rms_stats(projected_gap),
#                     'conv_vs_post_bn_gap_cosine': _tensor_cosine_stats(conv_gap, projected_gap),
#                 },
#             }
#             if source_diagnostic_payload is not None:
#                 diagnostic_payload['external_source_origin'] = source_diagnostic_payload
#             memory_bank.append(
#                 MemoryState(
#                     feature=projected,
#                     source_stages=(source_stage_index,),
#                     label=source_label,
#                     block_index=source_block_index,
#                     diagnostic_payload=diagnostic_payload,
#                 )
#             )
#         return memory_bank if memory_bank.num_states() > 0 else None

#     def _collect_stage_external_memory_source(
#         self,
#         stage_index: int,
#         stage: nn.Module,
#         stage_output: torch.Tensor,
#     ) -> torch.Tensor | MemoryState:
#         if self.attnres_external_memory_granularity == 'stage_partial_summary' and isinstance(stage, AttnResStageWrapper):
#             if stage.last_external_export_state is not None:
#                 return stage.last_external_export_state
#         return stage_output

#     def forward(self, x):
#         conv1 = self.conv1(x)
#         x = F.max_pool2d(conv1, kernel_size=3, stride=2, padding=1)
#         outs = []
#         prior_stage_outputs: list[torch.Tensor | MemoryState] = []
#         for idx, stage in enumerate(self.res_layers):
#             external_memory_bank = None
#             if idx in self.attnres_stage_index_set:
#                 external_memory_bank = self._build_external_memory_bank(idx, prior_stage_outputs)
#             if isinstance(stage, AttnResStageWrapper):
#                 x = stage(x, external_memory_bank=external_memory_bank)
#             else:
#                 x = stage(x)
#             prior_stage_outputs.append(self._collect_stage_external_memory_source(idx, stage, x))
#             if idx in self.return_idx:
#                 outs.append(x)
#         return outs




 # wtnet相关：这些定义已经上移到文件中更靠前的位置

from functools import partial
from typing import Callable, List, Optional, Tuple, Union
from timm.models.layers import trunc_normal_, AvgPool2dSame, DropPath,  GluMlp,\
    LayerNorm2d, create_conv2d, get_act_layer, make_divisible, to_ntuple

if __name__ == "__main__":
    model = PResNet(depth=50, variant='d', pretrained=False)
    x = torch.randn(1, 3, 224, 224)
    outs = model(x)
    for out in outs:
        print(out.shape)