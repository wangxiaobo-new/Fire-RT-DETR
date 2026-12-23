"""
独立镜像版 dense backbone。
COCOeval 总结:
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.581
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.896
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.606
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.749
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.572
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.611
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.458
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.675
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.675
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.788
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.626
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.695
 Average Recall     (AR) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.927
 Average Recall     (AR) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.719
当前文件同时承担 dense backbone 的独立实现和导出来源。
工程里的 PResNet_dense 现在可以直接从本文件导入。
"""

import os
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import register
from .common import FrozenBatchNorm2d

from functools import partial
from typing import Callable, List, Optional, Tuple, Union
from timm.models.layers import trunc_normal_, AvgPool2dSame, DropPath,  GluMlp,\
    LayerNorm2d, create_conv2d, get_act_layer, make_divisible, to_ntuple

ResNet_cfg = {
    18: [2, 2, 2, 2],
    34: [3, 4, 6, 3],
    50: [3, 4, 6, 3],
    60: [3, 3, 9, 3],
    70: [3, 4, 6, 3],
    101: [3, 4, 23, 3],
}


donwload_url = {
    18: 'https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet18_vd_pretrained_from_paddle.pth',
    34: 'https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet34_vd_pretrained_from_paddle.pth',
    50: 'https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet50_vd_ssld_v2_pretrained_from_paddle.pth',
    101: 'https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet101_vd_ssld_pretrained_from_paddle.pth',
}


local_weights = {
    18: 'ResNet18_vd_pretrained_from_paddle.pth',
    34: 'ResNet34_vd_pretrained_from_paddle.pth',
    50: 'ResNet50_vd_ssld_v2_pretrained_from_paddle.pth',
    101: 'ResNet101_vd_ssld_pretrained_from_paddle.pth',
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

def get_activation(act: str, inplace: bool = True):
    """根据字符串或模块实例返回对应的激活层。"""
    if act is None:
        return nn.Identity()
    if isinstance(act, nn.Module):
        return act
    act = act.lower()
    if act in {'silu', 'swish'}:
        m = nn.SiLU()
    elif act == 'relu':
        m = nn.ReLU()
    elif act == 'leaky_relu':
        m = nn.LeakyReLU()
    elif act == 'gelu':
        m = nn.GELU()
    elif act == 'hardsigmoid':
        m = nn.Hardsigmoid()
    else:
        raise RuntimeError(f'不支持的激活函数: {act}')

    if hasattr(m, 'inplace'):
        m.inplace = inplace

    return m


class ConvNormLayer(nn.Module):
    def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
        super().__init__()
        self.conv = nn.Conv2d(
            ch_in,
            ch_out,
            kernel_size,
            stride,
            padding=(kernel_size - 1) // 2 if padding is None else padding,
            bias=bias,
        )
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = get_activation(act)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, ch_in, ch_out, stride, shortcut, act='relu', variant='b'):
        super().__init__()
        self.shortcut = shortcut

        if not shortcut:
            if variant == 'd' and stride == 2:
                self.short = nn.Sequential(OrderedDict([
                    ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                    ('conv', ConvNormLayer(ch_in, ch_out, 1, 1)),
                ]))
            else:
                self.short = ConvNormLayer(ch_in, ch_out, 1, stride)

        self.branch2a = ConvNormLayer(ch_in, ch_out, 3, stride, act=act)
        self.branch2b = ConvNormLayer(ch_out, ch_out, 3, 1, act=None)
        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        out = self.branch2a(x)
        out = self.branch2b(out)
        short = x if self.shortcut else self.short(x)
        out = out + short
        out = self.act(out)
        return out


class BottleNeck(nn.Module):
    expansion = 4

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
                    ('conv', ConvNormLayer(ch_in, ch_out * self.expansion, 1, 1)),
                ]))
            else:
                self.short = ConvNormLayer(ch_in, ch_out * self.expansion, 1, stride)

        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        out = self.branch2a(x)
        out = self.branch2b(out)
        out = self.branch2c(out)
        short = x if self.shortcut else self.short(x)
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



class TrueDensePreNormActConv(nn.Module):
    def __init__(self, ch_in, ch_out, kernel_size, stride=1, padding=None, bias=False, act='relu'):
        super().__init__()
        if padding is None:
            padding = (kernel_size - 1) // 2
        self.norm = nn.BatchNorm2d(ch_in)
        self.act = nn.Identity() if act is None else get_activation(act)
        self.conv = nn.Conv2d(
            ch_in,
            ch_out,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
        )

    def forward(self, x):
        return self.conv(self.act(self.norm(x)))


class TrueDenseBottleNeck(nn.Module):
    def __init__(
        self,
        current_channels,
        growth_channels,
        stride=1,
        shortcut=True,
        act='relu',
        variant='b',
        bottleneck_ratio=4.0,
    ):
        super().__init__()
        if stride != 1:
            raise ValueError(f'TrueDenseBottleNeck 仅支持 stride=1，收到 {stride}')
        self.shortcut = bool(shortcut)
        if not self.shortcut:
            raise ValueError('TrueDenseBottleNeck 仅支持内部 residual shortcut=identity')

        self.current_channels = int(current_channels)
        self.growth_channels = int(growth_channels)
        mid_channels = max(
            self.growth_channels,
            int(round(self.current_channels / float(bottleneck_ratio))),
        )
        self.branch2a = TrueDensePreNormActConv(self.current_channels, mid_channels, 1, 1, padding=0, act=act)
        self.branch2b = TrueDensePreNormActConv(mid_channels, mid_channels, 3, 1, padding=1, act=act)
        self.branch2c = TrueDensePreNormActConv(mid_channels, self.current_channels, 1, 1, padding=0, act=act)
        self.out_act = nn.Identity() if act is None else get_activation(act)
        self.short = nn.Identity()
        self.growth_head = TrueDensePreNormActConv(
            self.current_channels,
            self.growth_channels,
            1,
            1,
            padding=0,
            act=act,
        )

    def forward(self, x):
        main = self.branch2a(x)
        main = self.branch2b(main)
        main = self.branch2c(main)
        if self.shortcut:
            short = x
        else:
            short = self.short(x)
        residual_out = self.out_act(main + short)
        growth_out = self.growth_head(residual_out)
        return torch.cat([residual_out, growth_out], dim=1)


class TrueDenseBlocks(nn.Module):
    def __init__(
        self,
        block,
        ch_in,
        ch_out,
        count,
        stage_num,
        act='relu',
        variant='b',
        true_dense_growth_ratio=0.125,
        true_dense_min_growth=16,
        true_dense_max_growth=128,
        true_dense_bottleneck_ratio=4.0,
    ):
        super().__init__()
        if count <= 0:
            raise ValueError(f'TrueDenseBlocks 需要正数 block 数量，收到 {count}')
        if getattr(block, 'expansion', None) != BottleNeck.expansion:
            raise ValueError('TrueDenseBlocks 当前仅支持 BottleNeck 深层网络')

        self.stage_num = int(stage_num)
        self.stage_base_channels = int(ch_out)
        self.stage_out_channels = int(ch_out * block.expansion)
        self.growth_ratio = float(true_dense_growth_ratio)
        self.min_growth = max(1, int(true_dense_min_growth))
        self.max_growth = None if true_dense_max_growth is None else max(1, int(true_dense_max_growth))
        self.bottleneck_ratio = float(true_dense_bottleneck_ratio)
        self.growth_channels = self._resolve_growth_channels()

        self.first_block = block(
            ch_in,
            ch_out,
            stride=2 if stage_num != 2 else 1, # stage2不下采样，stage3/4/5下采样2倍
            shortcut=False,
            variant=variant,
            act=act,
        )
        self.dense_blocks = nn.ModuleList()
        self.dense_block_input_channels = []
        self.dense_block_output_channels = [self.stage_out_channels]
        current_channels = self.stage_out_channels

        for _ in range(max(0, count - 1)):
            self.dense_block_input_channels.append(current_channels)
            next_block = TrueDenseBottleNeck(
                current_channels=current_channels,
                growth_channels=self.growth_channels,
                stride=1,
                shortcut=True,
                act=act,
                variant=variant,
                bottleneck_ratio=self.bottleneck_ratio,
            )
            self.dense_blocks.append(next_block)
            current_channels += self.growth_channels
            self.dense_block_output_channels.append(current_channels)

        self.output_before_adapter_channels = current_channels
        if current_channels == self.stage_out_channels:
            self.stage_output_adapter = nn.Identity()
        else:
            self.stage_output_adapter = TrueDensePreNormActConv(
                current_channels,
                self.stage_out_channels,
                1,
                1,
                padding=0,
                act=act,
            )

    def _resolve_growth_channels(self):
        growth = int(round(self.stage_base_channels * self.growth_ratio))
        growth = max(self.min_growth, growth)
        if self.max_growth is not None:
            growth = min(self.max_growth, growth)
        return max(1, growth)

    def forward(self, x):
        current = self.first_block(x)
        for dense_block in self.dense_blocks:
            current = dense_block(current)
        return self.stage_output_adapter(current)




@register()
class PResNet_true_dense(nn.Module):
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
        true_dense_stages=(4,),
        true_dense_growth_ratio=0.125,
        true_dense_min_growth=16,
        true_dense_max_growth=128,
        true_dense_bottleneck_ratio=4.0,
        pretrained_load_mode='resnet_only',
        true_dense_log_init=True,
    ):
        super().__init__()
        if depth < 50:
            raise ValueError('PResNet_true_dense 仅支持 BottleNeck 深层网络')

        block_nums = ResNet_cfg[depth]
        ch_in = 64
        if variant in ['c', 'd']:
            conv_def = [
                [3, ch_in // 2, 3, 2, 'conv1_1'],
                [ch_in // 2, ch_in // 2, 3, 1, 'conv1_2'],
                [ch_in // 2, ch_in, 3, 1, 'conv1_3'],
            ]
        else:
            conv_def = [[3, ch_in, 7, 2, 'conv1_1']]

        self.conv1 = nn.Sequential(OrderedDict([
            (name, ConvNormLayer(cin, cout, k, s, act=act)) for cin, cout, k, s, name in conv_def
        ]))

        ch_out_list = [64, 128, 256, 512]
        block = BottleNeck
        _out_channels = [block.expansion * v for v in ch_out_list]
        _out_strides = [4, 8, 16, 32]
        true_dense_stages = sorted({int(stage_idx) for stage_idx in true_dense_stages})
        if any(stage_idx < 2 or stage_idx > num_stages + 1 for stage_idx in true_dense_stages):
            raise ValueError(f'true_dense_stages 越界: {true_dense_stages}')

        self.res_layers = nn.ModuleList()
        self.true_dense_stage_summaries = []
        for i in range(num_stages):
            stage_num = i + 2
            out_ch = ch_out_list[i]
            if stage_num in true_dense_stages:
                stage = TrueDenseBlocks(
                    block,
                    ch_in,
                    out_ch,
                    block_nums[i],
                    stage_num,
                    act=act,
                    variant=variant,
                    true_dense_growth_ratio=true_dense_growth_ratio,
                    true_dense_min_growth=true_dense_min_growth,
                    true_dense_max_growth=true_dense_max_growth,
                    true_dense_bottleneck_ratio=true_dense_bottleneck_ratio,
                )
                self.true_dense_stage_summaries.append({
                    'stage_num': stage_num,
                    'stage_base_channels': stage.stage_base_channels,
                    'stage_out_channels': stage.stage_out_channels,
                    'growth_channels': stage.growth_channels,
                    'dense_block_input_channels': tuple(stage.dense_block_input_channels),
                    'output_before_adapter_channels': stage.output_before_adapter_channels,
                })
            else:
                stage = Blocks(
                    block,
                    ch_in,
                    out_ch,
                    block_nums[i],
                    stage_num,
                    act=act,
                    variant=variant,
                )
            self.res_layers.append(stage)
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
                    state = torch.hub.load_state_dict_from_url(
                        donwload_url[depth], map_location='cpu', model_dir=local_model_dir
                    )
                else:
                    state = torch.load(pretrained, map_location='cpu')
            _load_matching_state_dict(
                self,
                state,
                load_mode=pretrained_load_mode,
                log_prefix='PResNet_true_dense',
                verbose=true_dense_log_init,
            )

        self.true_dense_stages = true_dense_stages
        self.true_dense_growth_ratio = true_dense_growth_ratio
        self.true_dense_min_growth = true_dense_min_growth
        self.true_dense_max_growth = true_dense_max_growth
        self.true_dense_bottleneck_ratio = true_dense_bottleneck_ratio
        self.pretrained_load_mode = pretrained_load_mode

        if true_dense_log_init:
            print(
                'PResNet_true_dense settings: '
                f'stages={self.true_dense_stages}, '
                f'growth_ratio={self.true_dense_growth_ratio}, '
                f'min_growth={self.true_dense_min_growth}, '
                f'max_growth={self.true_dense_max_growth}, '
                f'bottleneck_ratio={self.true_dense_bottleneck_ratio}'
            )
            for summary in self.true_dense_stage_summaries:
                print(
                    'PResNet_true_dense stage summary: '
                    f"stage={summary['stage_num']}, "
                    f"base={summary['stage_base_channels']}, "
                    f"out={summary['stage_out_channels']}, "
                    f"growth={summary['growth_channels']}, "
                    f"dense_inputs={list(summary['dense_block_input_channels'])}, "
                    f"pre_adapter={summary['output_before_adapter_channels']}"
                )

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



class LatentStageEntry(nn.Module):
    """Stage 首块先进入 latent width，而不是立即扩到 4x stage 输出宽度。"""

    def __init__(self, ch_in, latent_channels, stride, act='relu', variant='b'):
        super().__init__()
        if variant == 'a':
            stride1, stride2 = stride, 1
        else:
            stride1, stride2 = 1, stride

        self.branch2a = ConvNormLayer(ch_in, latent_channels, 1, stride1, act=act)
        self.branch2b = ConvNormLayer(latent_channels, latent_channels, 3, stride2, act=act)
        self.branch2c = ConvNormLayer(latent_channels, latent_channels, 1, 1)

        if stride == 1 and ch_in == latent_channels:
            self.short = nn.Identity()
        elif variant == 'd' and stride == 2:
            self.short = nn.Sequential(OrderedDict([
                ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                ('conv', ConvNormLayer(ch_in, latent_channels, 1, 1)),
            ]))
        else:
            self.short = ConvNormLayer(ch_in, latent_channels, 1, stride)

        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        out = self.branch2a(x)
        out = self.branch2b(out)
        out = self.branch2c(out)
        short = x if isinstance(self.short, nn.Identity) else self.short(x)
        out = out + short
        out = self.act(out)
        return out


class LatentDenseBottleNeck(nn.Module):
    """在 latent carrier 上做残差更新，再只追加 growth 通道。"""

    def __init__(
        self,
        current_channels,
        growth_channels,
        act='relu',
        bottleneck_ratio=4.0,
    ):
        super().__init__()
        self.current_channels = int(current_channels)
        self.growth_channels = int(growth_channels)
        mid_channels = max(
            self.growth_channels,
            int(round(self.current_channels / float(bottleneck_ratio))),
        )
        self.branch2a = TrueDensePreNormActConv(
            self.current_channels,
            mid_channels,
            1,
            1,
            padding=0,
            act=act,
        )
        self.branch2b = TrueDensePreNormActConv(mid_channels, mid_channels, 3, 1, padding=1, act=act)
        self.branch2c = TrueDensePreNormActConv(
            mid_channels,
            self.current_channels,
            1,
            1,
            padding=0,
            act=act,
        )
        self.out_act = nn.Identity() if act is None else get_activation(act)
        self.growth_head = TrueDensePreNormActConv(
            self.current_channels,
            self.growth_channels,
            1,
            1,
            padding=0,
            act=act,
        )

    def forward(self, x):
        main = self.branch2a(x)
        main = self.branch2b(main)
        main = self.branch2c(main)
        residual_out = self.out_act(main + x)
        growth_out = self.growth_head(residual_out)
        return torch.cat([residual_out, growth_out], dim=1)


class LatentDenseStage(nn.Module):
    """在窄 latent width 内增长，阶段末尾一次性恢复到标准检测宽度。"""

    def __init__(
        self,
        block,
        ch_in,
        ch_out,
        count,
        stage_num,
        act='relu',
        variant='b',
        latent_stage_ratio=1.0,
        latent_stage_min_channels=16,
        latent_stage_max_channels=None,
        latent_dense_growth_ratio=1.0,
        latent_dense_min_growth=16,
        latent_dense_max_growth=128,
        latent_dense_bottleneck_ratio=4.0,
    ):
        super().__init__()
        if count <= 0:
            raise ValueError(f'LatentDenseStage 需要正数 block 数量，收到 {count}')
        if getattr(block, 'expansion', None) != BottleNeck.expansion:
            raise ValueError('LatentDenseStage 当前仅支持 BottleNeck 深层网络')

        self.stage_num = int(stage_num)
        self.stage_base_channels = int(ch_out)
        self.stage_output_channels = int(ch_out * block.expansion)
        self.latent_stage_ratio = float(latent_stage_ratio)
        self.latent_stage_min_channels = max(1, int(latent_stage_min_channels))
        self.latent_stage_max_channels = None if latent_stage_max_channels is None else max(1, int(latent_stage_max_channels))
        self.latent_dense_growth_ratio = float(latent_dense_growth_ratio)
        self.latent_dense_min_growth = max(1, int(latent_dense_min_growth))
        self.latent_dense_max_growth = None if latent_dense_max_growth is None else max(1, int(latent_dense_max_growth))
        self.latent_dense_bottleneck_ratio = float(latent_dense_bottleneck_ratio)

        self.latent_channels = self._resolve_latent_channels()
        self.growth_channels = self._resolve_growth_channels()

        entry_stride = 2 if stage_num != 2 else 1
        self.stage_entry = LatentStageEntry(
            ch_in,
            self.latent_channels,
            stride=entry_stride,
            act=act,
            variant=variant,
        )

        self.latent_dense_blocks = nn.ModuleList()
        self.latent_block_input_channels = []
        self.latent_block_output_channels = [self.latent_channels]
        current_channels = self.latent_channels

        for _ in range(max(0, count - 1)):
            self.latent_block_input_channels.append(current_channels)
            self.latent_dense_blocks.append(
                LatentDenseBottleNeck(
                    current_channels=current_channels,
                    growth_channels=self.growth_channels,
                    act=act,
                    bottleneck_ratio=self.latent_dense_bottleneck_ratio,
                )
            )
            current_channels += self.growth_channels
            self.latent_block_output_channels.append(current_channels)

        self.output_before_exit_channels = current_channels
        if current_channels == self.stage_output_channels:
            self.stage_exit_adapter = nn.Identity()
        else:
            # 这里对应检测版的阶段出口变换层：只在 stage 末尾恢复标准输出宽度。
            self.stage_exit_adapter = TrueDensePreNormActConv(
                current_channels,
                self.stage_output_channels,
                1,
                1,
                padding=0,
                act=act,
            )

    def _resolve_latent_channels(self):
        latent_channels = int(round(self.stage_base_channels * self.latent_stage_ratio))
        latent_channels = max(self.latent_stage_min_channels, latent_channels)
        if self.latent_stage_max_channels is not None:
            latent_channels = min(self.latent_stage_max_channels, latent_channels)
        return max(1, latent_channels)

    def _resolve_growth_channels(self):
        growth_channels = int(round(self.latent_channels * self.latent_dense_growth_ratio))
        growth_channels = max(self.latent_dense_min_growth, growth_channels)
        if self.latent_dense_max_growth is not None:
            growth_channels = min(self.latent_dense_max_growth, growth_channels)
        return max(1, growth_channels)

    def forward(self, x):
        current = self.stage_entry(x)
        for dense_block in self.latent_dense_blocks:
            current = dense_block(current)
        return self.stage_exit_adapter(current)


@register()
class PResNet_latent_dense(nn.Module):
    """独立 latent-dense backbone。

    设计目标：
    1. 每个目标 stage 先进入基础通道宽度的 latent stage，而不是立即扩到 4x 输出宽度。
    2. dense 增长只发生在 latent width 内，避免当前 true-dense 版本在 256/512/1024/2048 上直接滚动。
    3. 阶段末尾再一次性恢复到检测头保持不变的标准输出宽度。

    说明：
    - 默认 `latent_stage_ratio=1.0`，即 latent 宽度等于每个 stage 的基础宽度 64/128/256/512。
    - 默认 `latent_dense_max_growth=128`，用于抑制深层 stage 的 growth 继续放大。
    - 若想恢复更“严格”的方案，可把 `latent_dense_max_growth=None`。
    """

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
        latent_dense_stages=(4,),
        latent_stage_ratio=1.0,
        latent_stage_min_channels=16,
        latent_stage_max_channels=None,
        latent_dense_growth_ratio=1.0,
        latent_dense_min_growth=16,
        latent_dense_max_growth=128,
        latent_dense_bottleneck_ratio=4.0,
        pretrained_load_mode='resnet_only',
        latent_dense_log_init=True,
    ):
        super().__init__()
        if depth < 50:
            raise ValueError('PResNet_latent_dense 仅支持 BottleNeck 深层网络')

        block_nums = ResNet_cfg[depth]
        ch_in = 64
        if variant in ['c', 'd']:
            conv_def = [
                [3, ch_in // 2, 3, 2, 'conv1_1'],
                [ch_in // 2, ch_in // 2, 3, 1, 'conv1_2'],
                [ch_in // 2, ch_in, 3, 1, 'conv1_3'],
            ]
        else:
            conv_def = [[3, ch_in, 7, 2, 'conv1_1']]

        self.conv1 = nn.Sequential(OrderedDict([
            (name, ConvNormLayer(cin, cout, k, s, act=act)) for cin, cout, k, s, name in conv_def
        ]))

        ch_out_list = [64, 128, 256, 512]
        block = BottleNeck
        _out_channels = [block.expansion * v for v in ch_out_list]
        _out_strides = [4, 8, 16, 32]
        latent_dense_stages = sorted({int(stage_idx) for stage_idx in latent_dense_stages})
        if any(stage_idx < 2 or stage_idx > num_stages + 1 for stage_idx in latent_dense_stages):
            raise ValueError(f'latent_dense_stages 越界: {latent_dense_stages}')

        self.res_layers = nn.ModuleList()
        self.latent_dense_stage_summaries = []
        for i in range(num_stages):
            stage_num = i + 2
            out_ch = ch_out_list[i]
            if stage_num in latent_dense_stages:
                stage = LatentDenseStage(
                    block,
                    ch_in,
                    out_ch,
                    block_nums[i],
                    stage_num,
                    act=act,
                    variant=variant,
                    latent_stage_ratio=latent_stage_ratio,
                    latent_stage_min_channels=latent_stage_min_channels,
                    latent_stage_max_channels=latent_stage_max_channels,
                    latent_dense_growth_ratio=latent_dense_growth_ratio,
                    latent_dense_min_growth=latent_dense_min_growth,
                    latent_dense_max_growth=latent_dense_max_growth,
                    latent_dense_bottleneck_ratio=latent_dense_bottleneck_ratio,
                )
                self.latent_dense_stage_summaries.append({
                    'stage_num': stage_num,
                    'stage_base_channels': stage.stage_base_channels,
                    'latent_channels': stage.latent_channels,
                    'stage_output_channels': stage.stage_output_channels,
                    'growth_channels': stage.growth_channels,
                    'latent_block_input_channels': tuple(stage.latent_block_input_channels),
                    'output_before_exit_channels': stage.output_before_exit_channels,
                })
            else:
                stage = Blocks(
                    block,
                    ch_in,
                    out_ch,
                    block_nums[i],
                    stage_num,
                    act=act,
                    variant=variant,
                )
            self.res_layers.append(stage)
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
                    state = torch.hub.load_state_dict_from_url(
                        donwload_url[depth], map_location='cpu', model_dir=local_model_dir
                    )
                else:
                    state = torch.load(pretrained, map_location='cpu')
            _load_matching_state_dict(
                self,
                state,
                load_mode=pretrained_load_mode,
                log_prefix='PResNet_latent_dense',
                verbose=latent_dense_log_init,
            )

        self.latent_dense_stages = latent_dense_stages
        self.latent_stage_ratio = latent_stage_ratio
        self.latent_stage_min_channels = latent_stage_min_channels
        self.latent_stage_max_channels = latent_stage_max_channels
        self.latent_dense_growth_ratio = latent_dense_growth_ratio
        self.latent_dense_min_growth = latent_dense_min_growth
        self.latent_dense_max_growth = latent_dense_max_growth
        self.latent_dense_bottleneck_ratio = latent_dense_bottleneck_ratio
        self.pretrained_load_mode = pretrained_load_mode

        if latent_dense_log_init:
            print(
                'PResNet_latent_dense settings: '
                f'stages={self.latent_dense_stages}, '
                f'latent_stage_ratio={self.latent_stage_ratio}, '
                f'latent_stage_min_channels={self.latent_stage_min_channels}, '
                f'latent_stage_max_channels={self.latent_stage_max_channels}, '
                f'latent_dense_growth_ratio={self.latent_dense_growth_ratio}, '
                f'latent_dense_min_growth={self.latent_dense_min_growth}, '
                f'latent_dense_max_growth={self.latent_dense_max_growth}, '
                f'latent_dense_bottleneck_ratio={self.latent_dense_bottleneck_ratio}'
            )
            for summary in self.latent_dense_stage_summaries:
                print(
                    'PResNet_latent_dense stage summary: '
                    f"stage={summary['stage_num']}, "
                    f"base={summary['stage_base_channels']}, "
                    f"latent={summary['latent_channels']}, "
                    f"out={summary['stage_output_channels']}, "
                    f"growth={summary['growth_channels']}, "
                    f"latent_inputs={list(summary['latent_block_input_channels'])}, "
                    f"pre_exit={summary['output_before_exit_channels']}"
                )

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