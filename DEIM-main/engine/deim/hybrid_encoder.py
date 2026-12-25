"""
DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from D-FINE (https://github.com/Peterande/D-FINE/)
Copyright (c) 2024 D-FINE Authors. All Rights Reserved.
"""

import copy
from collections import OrderedDict

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import get_activation
from .HS_FPN import HFP, SDP, DctSpatialInteraction_fft_SMSA
# HFP2 暂未实现，使用 try/except 避免阻塞其他模块导入
try:
    from .HS_FPN import HFP2
except ImportError:
    HFP2 = None

from ..core import register
from mamba_ssm.modules.mamba2 import Mamba2
from VMamba.classification.models.vmamba import SS2D, SS2Dm0,VSSBlock

__all__ = ['HybridEncoder']


# Adapter to let VSSBlock be used inside TransformerEncoder (which calls
# layers as layer(src, src_mask=..., pos_embed=...)). VSSBlock.forward
# only accepts the input tensor, so this adapter forwards and ignores
# extra keyword args.
class VSSBlockAdapter(nn.Module):
    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block

    def forward(self, src, src_mask=None, pos_embed=None):
        return self.block(src)


# 维度置换包装器：用以在模块链中方便地执行 Tensor.permute 操作
class Permute(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.args = args

    def forward(self, x: torch.Tensor):
        return x.permute(*self.args)


class ConvNormLayer_fuse(nn.Module):
    """
    融合 Conv + BN (+ activation) 的层。
    - 训练/调试阶段使用 `conv` + `norm`；可通过 `convert_to_deploy()` 将 BN 融合进 Conv，生成 `conv_bn_fused` 以便部署。
    """
    def __init__(self, ch_in, ch_out, kernel_size, stride, g=1, padding=None, bias=False, act=None):
        super().__init__()
        padding = (kernel_size-1)//2 if padding is None else padding
        self.conv = nn.Conv2d(
            ch_in,
            ch_out,
            kernel_size,
            stride,
            groups=g,
            padding=padding,
            bias=bias)
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = nn.Identity() if act is None else get_activation(act)
        self.ch_in, self.ch_out, self.kernel_size, self.stride, self.g, self.padding, self.bias = \
            ch_in, ch_out, kernel_size, stride, g, padding, bias

    def forward(self, x):
        """
        前向计算：若已融合 BN（存在 `conv_bn_fused`），直接使用融合后的卷积；否则按 `norm(conv(x))` 执行并应用激活。

        Args:
            x (Tensor): 输入张量 [B, C, H, W]

        Returns:
            Tensor: 处理后的输出
        """
        if hasattr(self, 'conv_bn_fused'):
            y = self.conv_bn_fused(x)
        else:
            y = self.norm(self.conv(x))
        return self.act(y)

    def convert_to_deploy(self):
        """
        将当前 Conv+BN 结构融合为单个卷积 `conv_bn_fused`，以便于部署时使用更少的算子。
        融合后会删除原始的 `conv` 与 `norm` 属性。
        """
        if not hasattr(self, 'conv_bn_fused'):
            self.conv_bn_fused = nn.Conv2d(
                self.ch_in,
                self.ch_out,
                self.kernel_size,
                self.stride,
                groups=self.g,
                padding=self.padding,
                bias=True)

        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv_bn_fused.weight.data = kernel
        self.conv_bn_fused.bias.data = bias
        self.__delattr__('conv')
        self.__delattr__('norm')

    def get_equivalent_kernel_bias(self):
        """
        计算 Conv 与 BN 融合后的等效 kernel 与 bias，返回 (kernel, bias)。
        """
        kernel3x3, bias3x3 = self._fuse_bn_tensor()

        return kernel3x3, bias3x3

    def _fuse_bn_tensor(self):
        """
        内部辅助：执行 Conv 权重与 BN 参数融合的数值计算。
        返回值为 (kernel * scale, bias_adjusted)。
        """
        kernel = self.conv.weight
        running_mean = self.norm.running_mean
        running_var = self.norm.running_var
        gamma = self.norm.weight
        beta = self.norm.bias
        eps = self.norm.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std


class ConvNormLayer(nn.Module):
    """
    标准 Conv -> BN -> Activation 封装层，供训练阶段使用。
    """
    def __init__(self, ch_in, ch_out, kernel_size, stride, g=1, padding=None, bias=False, act=None):
        super().__init__()
        padding = (kernel_size-1)//2 if padding is None else padding
        self.conv = nn.Conv2d(
            ch_in,
            ch_out,
            kernel_size,
            stride,
            groups=g,
            padding=padding,
            bias=bias)
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        """
        前向计算：按 conv -> bn -> act 顺序返回结果。

        Args:
            x (Tensor): 输入张量 [B, C, H, W]

        Returns:
            Tensor: 输出张量
        """
        return self.act(self.norm(self.conv(x)))


# TODO, add activation for cv1 following YOLOv10
# self.cv1 = Conv(c1, c2, 1, 1)
# self.cv2 = Conv(c2, c2, k=k, s=s, g=c2, act=False)
class SCDown(nn.Module):
    """
    下采样模块：先用 1x1 投影，再用 depthwise conv（或可分离 conv）进行下采样。
    """
    def __init__(self, c1, c2, k, s, act=None):
        super().__init__()
        self.cv1 = ConvNormLayer_fuse(c1, c2, 1, 1)
        self.cv2 = ConvNormLayer_fuse(c2, c2, k, s, c2)

    def forward(self, x):
        """
        前向：先通过 `cv1` 降低通道，再通过 `cv2` 下采样并返回结果。
        """
        return self.cv2(self.cv1(x))


class VGGBlock(nn.Module):
    """
    轻量的 VGG 风格块：包含 3x3 分支和 1x1 分支，两者相加后通过激活函数。
    支持 `convert_to_deploy()` 将两分支合并为单个 3x3 卷积用于部署。
    """
    def __init__(self, ch_in, ch_out, act='relu'):
        super().__init__()
        self.ch_in = ch_in
        self.ch_out = ch_out
        self.conv1 = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1, act=None)
        self.conv2 = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0, act=None)
        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        """
        前向：若已合并为单 conv（部署模式），直接调用；否则计算两分支之和并激活返回。
        """
        if hasattr(self, 'conv'):
            y = self.conv(x)
        else:
            y = self.conv1(x) + self.conv2(x)

        return self.act(y)

    def convert_to_deploy(self):
        if not hasattr(self, 'conv'):
            self.conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1)

        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv.weight.data = kernel
        self.conv.bias.data = bias
        self.__delattr__('conv1')
        self.__delattr__('conv2')

    def get_equivalent_kernel_bias(self):
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)

        return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1), bias3x3 + bias1x1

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


class CSPLayer(nn.Module):
    """
    CSP 模块封装：包含两路输入分支、若干 bottleneck（由 `bottletype` 指定），并在末尾合并通道输出。
    通常用作轻量特征融合的基本单元。
    """
    def __init__(self,
                 in_channels,
                 out_channels,
                 num_blocks=3,
                 expansion=1.0,
                 bias=False,
                 act="silu",
                 bottletype=VGGBlock):
        super(CSPLayer, self).__init__()
        hidden_channels = int(out_channels * expansion)
        self.conv1 = ConvNormLayer_fuse(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
        self.conv2 = ConvNormLayer_fuse(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
        self.bottlenecks = nn.Sequential(*[
            bottletype(hidden_channels, hidden_channels, act=act) for _ in range(num_blocks)
        ])
        if hidden_channels != out_channels:
            self.conv3 = ConvNormLayer_fuse(hidden_channels, out_channels, 1, 1, bias=bias, act=act)
        else:
            self.conv3 = nn.Identity()

    def forward(self, x):
        """
        前向执行：计算两路分支（`conv1` 与 `conv2`），将 `conv1` 的结果通过 bottleneck 序列进一步处理，最后合并并通过 `conv3` 投影输出。

        Args:
            x (Tensor): 输入特征图

        Returns:
            Tensor: 输出特征图
        """
        x_2 = self.conv2(x)
        x_1 = self.conv1(x)
        x_1 = self.bottlenecks(x_1)
        return self.conv3(x_1 + x_2)

class RepNCSPELAN4(nn.Module):
    """
    csp-elan
    复合 CSP+ELAN 结构实现，用于 neck/融合模块，包含分块处理与多分支融合。
    """
    def __init__(self, c1, c2, c3, c4, n=3,
                 bias=False,
                 act="silu"):
        super().__init__()
 
        self.c = c3 // 2#中间通道 c3（用于首次投影） 把 c3 分为两半用于分块。
        self.cv1 = ConvNormLayer_fuse(c1, c3, 1, 1, bias=bias, act=act)
        self.cv2 = nn.Sequential(CSPLayer(c3//2, c4, n, 1, bias=bias, act=act, bottletype=VGGBlock), ConvNormLayer_fuse(c4, c4, 3, 1, bias=bias, act=act))
        self.cv3 = nn.Sequential(CSPLayer(c4, c4, n, 1, bias=bias, act=act, bottletype=VGGBlock), ConvNormLayer_fuse(c4, c4, 3, 1, bias=bias, act=act))
        self.cv4 = ConvNormLayer_fuse(c3+(2*c4), c2, 1, 1, bias=bias, act=act)

    def forward_chunk(self, x):
        """
        分块前向：对 `cv1(x)` 按通道分块处理，逐步将块输入后续分支并最后拼接输出。
        """
        y = list(self.cv1(x).chunk(2, 1))#等价于 torch.chunk(tensor, 2, dim=1)，
        #把 tensor 沿维度 1（本文件里是通道维）分成 2 份并返回一个元组/列表。
        y.extend((m(y[-1])) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))

    def forward(self, x):
        """
        标准前向：对输入按预设通道数切分，然后通过多个分支融合并返回拼接结果。
        """
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))


# transformer
class TransformerEncoderLayer(nn.Module):
    """
    标准 Transformer 编码器层：包含多头自注意力、前馈网络（FFN）、LayerNorm 与残差连接。
    支持 `normalize_before` 配置以选择在子层前后应用归一化。
    """
    def __init__(self,
                 d_model,
                 nhead,
                 dim_feedforward=2048,
                 dropout=0.1,
                 activation="relu",
                 normalize_before=False):
        super().__init__()
        self.normalize_before = normalize_before

        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)
        
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = get_activation(activation)

    @staticmethod
    def with_pos_embed(tensor, pos_embed):
        """
        将位置编码加到张量上（若 `pos_embed` 为 None 则返回原张量）。

        Args:
            tensor (Tensor): 输入张量
            pos_embed (Tensor|None): 位置编码

        Returns:
            Tensor: 加上位置编码后的张量或原张量
        """
        return tensor if pos_embed is None else tensor + pos_embed

    def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
        """
        前向执行：按多头自注意力 -> 残差+归一化 -> 前馈网络 -> 残差+归一化 的顺序处理输入。

        Args:
            src (Tensor): 输入张量 [B, L, C]
            src_mask (Tensor|None): 注意力掩码
            pos_embed (Tensor|None): 位置编码

        Returns:
            Tensor: 输出张量 [B, L, C]
        """
        residual = src
        if self.normalize_before:
            src = self.norm1(src)
        q = k = self.with_pos_embed(src, pos_embed)
        src, _ = self.self_attn(q, k, value=src, attn_mask=src_mask)

        src = residual + self.dropout1(src)
        if not self.normalize_before:
            src = self.norm1(src)

        residual = src
        if self.normalize_before:
            src = self.norm2(src)
        src = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = residual + self.dropout2(src)
        if not self.normalize_before:
            src = self.norm2(src)
        return src


class TransformerEncoder(nn.Module):
    """
    Transformer 编码器容器：按顺序堆叠多个 `TransformerEncoderLayer`，并提供可选的末端归一化。
    """
    def __init__(self, encoder_layer, num_layers, norm=None):
        super(TransformerEncoder, self).__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
        """
        逐层执行编码器层并返回最终输出，若配置了 `norm` 则在最后应用。

        Args:
            src (Tensor): 输入张量 [B, L, C]
            src_mask (Tensor|None): 注意力掩码
            pos_embed (Tensor|None): 位置编码

        Returns:
            Tensor: 编码输出 [B, L, C]
        """
        output = src
        for layer in self.layers:
            output = layer(output, src_mask=src_mask, pos_embed=pos_embed)

        if self.norm is not None:
            output = self.norm(output)

        return output


class Mamba2EncoderLayer(nn.Module):
    """
    Adapter that wraps `Mamba2` to present a Transformer-like encoder layer API:
    forward(src, src_mask=None, pos_embed=None) -> Tensor
    It adds `pos_embed` (if provided) to `src` then calls the underlying Mamba2 module.
    """
    def __init__(self, d_model, **mamba_kwargs):
        super().__init__()
        self.mamba = Mamba2(d_model, **mamba_kwargs)

    def forward(self, src, src_mask=None, pos_embed=None):
        # src: (B, L, C)
        if pos_embed is not None:
            try:
                src = src + pos_embed
            except Exception:
                # broadcast if needed
                src = src + pos_embed
        # Mamba2 expects (B, L, C)
        out = self.mamba(src)
        return out
class SS2DWrapper(nn.Module):
    """Wrap a non-`nn.Module` SS2Dm0-like object into an `nn.Module`.

    - Registers inner `nn.Parameter` attributes as module parameters so optimizers
      will see them.
    - Registers tensor attributes as buffers.
    - Keeps inner object in `self._inner` and synchronizes attributes before forward.
    """
    def __init__(self, inner):
        super().__init__()
        self._inner = inner
        self._param_names = []
        self._buffer_names = []
        # register parameters and buffers from inner
        for k, v in list(getattr(inner, "__dict__", {}).items()):
            if isinstance(v, torch.nn.Parameter):
                # attach as parameter on wrapper
                setattr(self, k, v)
                self._param_names.append(k)
            elif isinstance(v, torch.nn.Module):
                # attach submodule so its parameters are registered/moved with wrapper
                setattr(self, k, v)
                self._param_names.append(k)
            elif torch.is_tensor(v):
                # attach as buffer
                # avoid registering None or empty names
                try:
                    self.register_buffer(k, v)
                    self._buffer_names.append(k)
                except Exception:
                    pass

    def _sync_inner(self):
        # Ensure inner attributes point to current param/buffer tensors on wrapper
        for k in self._param_names:
            setattr(self._inner, k, getattr(self, k))
        for k in self._buffer_names:
            setattr(self._inner, k, getattr(self, k))

    def forward(self, x, **kwargs):
        # sync tensors then call inner's forwardm0 or forward
        self._sync_inner()
        if hasattr(self._inner, 'forwardm0'):
            # Prefer using the core m0 forward with force_fp32=True to avoid
            # mixed-precision instabilities in the m0 implementation.
            if hasattr(self._inner, 'forward_corem0'):
                try:
                    return self._inner.forward_corem0(x, force_fp32=True, **kwargs)
                except TypeError:
                    return self._inner.forwardm0(x, **kwargs)
                except Exception:
                    return self._inner.forwardm0(x, **kwargs)
            else:
                return self._inner.forwardm0(x, **kwargs)
        elif hasattr(self._inner, 'forward'):
            return self._inner.forward(x, **kwargs)
        else:
            raise RuntimeError('Inner SSM object has no forward/backward callable')

class SS2DEncoderLayer(nn.Module):
    def __init__(self, d_model, use_m0=True, **ssm_kwargs):
        """
        支持延迟初始化 SSM 的编码器层。
        """
        super().__init__()
        self.use_m0 = use_m0
        self._ssm_kwargs = dict(d_model=d_model, **ssm_kwargs)
        self.ssm = None
    @staticmethod
    def with_pos_embed(tensor, pos_embed):
        """
        将位置编码加到张量上（若 `pos_embed` 为 None 则返回原张量）。

        Args:
            tensor (Tensor): 输入张量
            pos_embed (Tensor|None): 位置编码

        Returns:
            Tensor: 加上位置编码后的张量或原张量
        """
        return tensor if pos_embed is None else tensor + pos_embed
    def _init_ssm(self, device=None, dtype=None):
        """
        创建并初始化 SSM，根据 use_m0 选择具体实现。
        接受可选的 `device` 与 `dtype`，并把新建的子模块移动到指定设备/数据类型，
        以避免 model.to(...) 与延迟初始化导致的 device mismatch 问题。
        """
        # 内部创建函数，支持在创建后移动到指定 device/dtype
        def _create_ssm(device=None, dtype=None):
            # Use stored ssm kwargs; do not require H/W here
            ssm_kwargs = dict(self._ssm_kwargs)
            if self.use_m0:
                ssm_obj = SS2D.__new__(SS2D)
                SS2D.__initm0__(ssm_obj, **ssm_kwargs)
                # ensure channel_first attr exists and set to False (we pass channel-last tensors)
                setattr(ssm_obj, 'channel_first', False)
                # wrap non-module SSM into an nn.Module so .to(), parameters, buffers and optimizer see them
                ssm = SS2DWrapper(ssm_obj)
            else:
                ssm = SS2D(**ssm_kwargs)
                try:
                    setattr(ssm, 'channel_first', False)
                except Exception:
                    pass
            # 移动到目标 device/dtype（如果提供），避免 device/dtype 不匹配
            if device is not None or dtype is not None:
                ssm.to(device=device, dtype=dtype)
            return ssm

        ssm = _create_ssm(device=device, dtype=dtype)
        self.ssm = ssm
    def forward(self, src, pos_embed=None) -> torch.Tensor:
        if pos_embed is not None:
            src = self.with_pos_embed(src, pos_embed)
        if self.ssm is None:
            self._init_ssm(device=src.device, dtype=src.dtype)
        out = self.ssm(src) 
        # flatten back to (B, L, C)
        return out


@register()
class HybridEncoder(nn.Module):
    __share__ = ['eval_spatial_size', ]

    def __init__(self,
                 in_channels=[512, 1024, 2048],
                 feat_strides=[8, 16, 32],
                 hidden_dim=256,
                 nhead=8,
                 dim_feedforward = 1024,
                 dropout=0.0,
                 enc_act='gelu',
                 use_encoder_idx=[2],#在哪些尺度上使用 transformer encoder
                 num_encoder_layers=1,
                 pe_temperature=10000,
                 expansion=1.0,
                 depth_mult=1.0,
                 act='silu',
                 eval_spatial_size=None,
                 version='dfine',
                 ):
        super().__init__()
        """
        HybridEncoder：混合型编码器与多尺度特征融合模块。

        功能：将 backbone 的多尺度特征投影到统一的隐藏维度，
        在指定尺度上执行 Transformer 编码器以增强上下文信息，
        然后通过自顶向下的 FPN 与自底向上的 PAN 路径融合特征并输出。
        """
        self.in_channels = in_channels
        self.feat_strides = feat_strides
        self.hidden_dim = hidden_dim
        self.use_encoder_idx = use_encoder_idx
        self.num_encoder_layers = num_encoder_layers
        self.pe_temperature = pe_temperature
        self.eval_spatial_size = eval_spatial_size
        self.out_channels = [hidden_dim for _ in range(len(in_channels))]
        self.out_strides = feat_strides

        # channel projection
        self.input_proj = nn.ModuleList()
        for in_channel in in_channels:
            proj = nn.Sequential(OrderedDict([
                    ('conv', nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False)),
                    ('norm', nn.BatchNorm2d(hidden_dim))
                ]))

            self.input_proj.append(proj)

        # encoder transformer
        encoder_layer = TransformerEncoderLayer(
            hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=enc_act
            )

        self.encoder = nn.ModuleList([
            TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers) for _ in range(len(use_encoder_idx))
        ])

        # top-down fpn
        self.lateral_convs = nn.ModuleList()
        self.fpn_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1, 0, -1):#从 len(in_channels)-1 递减到 1（不含 0）产生的序列是 n-1, n-2, ..., 1
            # TODO, add activation for those lateral convs
            if version == 'dfine':
                self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1))
            else:
                self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1, act=act))
            self.fpn_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2, round(expansion * hidden_dim // 2), round(3 * depth_mult), act=act) \
                if version == 'dfine' else CSPLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion, bottletype=VGGBlock)
            )

        # bottom-up pan
        self.downsample_convs = nn.ModuleList()
        self.pan_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1):
            self.downsample_convs.append(
                nn.Sequential(SCDown(hidden_dim, hidden_dim, 3, 2, act=act)) \
                if version == 'dfine' else ConvNormLayer_fuse(hidden_dim, hidden_dim, 3, 2, act=act)
            )
            self.pan_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2, round(expansion * hidden_dim // 2), round(3 * depth_mult), act=act) \
                if version == 'dfine' else CSPLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion, bottletype=VGGBlock)
            )

        self._reset_parameters()

    def _reset_parameters(self):
        """
        为需要的 encoder 索引生成并缓存 2D sin-cos 位置编码（当指定了 `eval_spatial_size` 时）。
        这些位置编码会以属性形式保存为 `pos_embed{idx}` 以便重复使用，避免每次 forward 重建。
        """
        if self.eval_spatial_size:
            for idx in self.use_encoder_idx:
                stride = self.feat_strides[idx]
                pos_embed = self.build_2d_sincos_position_embedding(
                    self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
                    self.hidden_dim, self.pe_temperature)
                setattr(self, f'pos_embed{idx}', pos_embed)
                # self.register_buffer(f'pos_embed{idx}', pos_embed)

    @staticmethod
    def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
        """
        生成 2D sin-cos 位置编码（DETR 风格）。

        Args:
            w (int): x 方向格点数（宽）
            h (int): y 方向格点数（高）
            embed_dim (int): 嵌入维度（必须能被 4 整除）
            temperature (float): 频率基数

        Returns:
            Tensor: 位置编码张量，形状 [1, w*h, embed_dim]
        """
        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h = torch.arange(int(h), dtype=torch.float32)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
        assert embed_dim % 4 == 0, \
            'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1. / (temperature ** omega)

        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]

        return torch.cat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

    def forward(self, feats):
        """
        前向流程：
        1. 将输入多尺度特征通过逐层投影转换为统一隐藏维度；
        2. 在 `use_encoder_idx` 指定的尺度上执行 Transformer 编码器以增强上下文；
        3. 通过自顶向下 FPN 融合，随后通过自底向上 PAN 进一步融合并生成输出特征列表；

        Args:
            feats (list[Tensor]): backbone 输出的多尺度特征，顺序与 `in_channels` 一致

        Returns:
            list[Tensor]: 融合后的多尺度特征
        """
        assert len(feats) == len(self.in_channels)
        #对所有 backbone 特征逐个调用投影层 形状从 [B, C_i, H, W] → [B, hidden_dim, H, W]。
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        # encoder
        #默认 use_encoder_idx=[2]，因此只有第 2（通常是最底层/最粗分辨率）那一尺度被编码一次
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]
                # flatten [B, C, H, W] to [B, HxW, C]
                src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)#先左后右 展平，再交换维度
                if self.training or self.eval_spatial_size is None:
                    pos_embed = self.build_2d_sincos_position_embedding(
                        w, h, self.hidden_dim, self.pe_temperature).to(src_flatten.device)
                else:
                    pos_embed = getattr(self, f'pos_embed{enc_ind}', None).to(src_flatten.device)
                memory :torch.Tensor = self.encoder[i](src_flatten, pos_embed=pos_embed)
                # --- debug: encoder output statistics ---
                try:
                    mem = memory.detach()
                    # compute basic stats along batch/seq/channel
                    stats = {
                        'shape': tuple(mem.shape),
                        'min': float(mem.min().item()) if mem.numel() > 0 else None,
                        'max': float(mem.max().item()) if mem.numel() > 0 else None,
                        'mean': float(mem.mean().item()) if mem.numel() > 0 else None,
                        'std': float(mem.std().item()) if mem.numel() > 0 else None,
                        'nan_any': bool(torch.isnan(mem).any().item()),
                        'inf_any': bool(torch.isinf(mem).any().item()),
                    }
                    if stats['nan_any'] or stats['inf_any']:
                        try:
                            torch.save({'memory': mem.cpu(), 'stats': stats}, '/tmp/enc_forward_stats.pt')
                        except Exception:
                            pass
                        print(f"ENCODER DEBUG: NaN/Inf detected in encoder output at index {enc_ind}: {stats}")
                    else:
                        # also save last good stats for inspection
                        try:
                            torch.save({'stats': stats}, '/tmp/enc_forward_last_stats.pt')
                        except Exception:
                            pass
                except Exception:
                    pass
                proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()

        # broadcasting and fusion
        inner_outs = [proj_feats[-1]]#最底层（最小分辨率、最大感受野）的投影特征放入队首。 初始化一个队列/栈
        for idx in range(len(self.in_channels) - 1, 0, -1):#从 N 到 1 递减 对应在逐层把低分辨率向更高分辨率传播的过程。
            feat_heigh = inner_outs[0] #读取 inner_outs 的首元素（最新融合后的较低分辨率特征）
            feat_low = proj_feats[idx - 1] #idx-1 对应更高分辨率层
            feat_heigh = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_heigh)
            #用 lateral_convs[...] 处理 feat_heigh（1x1 conv + BN），
            #保持通道数但准备上采样：输出仍 [B, C, H_cur, W_cur]
            inner_outs[0] = feat_heigh#把上采样放回原位置 给pan 使用
            upsample_feat = F.interpolate(feat_heigh, scale_factor=2., mode='nearest')#上采样 → 形状 [B, C, H_cur*2, W_cur*2]，与 feat_low 的空间尺寸对齐（H_low, W_low）
            inner_out = self.fpn_blocks[len(self.in_channels)-1-idx](torch.cat([upsample_feat, feat_low], dim=1))#拼接后，送入对应的 FPN 融合模块进行跨通道融合
            inner_outs.insert(0, inner_out)#将 inner_out 插入到 inner_outs 的最前面 从高分辨率到低分辨率

        outs = [inner_outs[0]]#最高分辨率的 FPN 输出作为 PAN 的起点
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_height = inner_outs[idx + 1] #低分辨率层
            downsample_feat = self.downsample_convs[idx](feat_low)#对齐到更低分辨率
            out = self.pan_blocks[idx](torch.cat([downsample_feat, feat_height], dim=1))
            outs.append(out)

        return outs


@register()
class HS1_HybridEncoder(nn.Module):
    __share__ = ['eval_spatial_size', ]

    def __init__(self,
                 in_channels=[512, 1024, 2048],
                 feat_strides=[8, 16, 32],
                 hidden_dim=256,
                 nhead=8,
                 dim_feedforward = 1024,
                 dropout=0.0,
                 enc_act='gelu',
                 use_encoder_idx=[2],
                 num_encoder_layers=1,
                 pe_temperature=10000,
                 expansion=1.0,
                 depth_mult=1.0,
                 act='silu',
                 eval_spatial_size=None,
                 version='dfine',
                 ):
        super().__init__()
        """
        HybridEncoder：混合型编码器与多尺度特征融合模块。

        功能：将 backbone 的多尺度特征投影到统一的隐藏维度，
        在指定尺度上执行 Transformer 编码器以增强上下文信息，
        然后通过自顶向下的 FPN 与自底向上的 PAN 路径融合特征并输出。
        """
        self.in_channels = in_channels
        self.feat_strides = feat_strides
        self.hidden_dim = hidden_dim
        self.use_encoder_idx = use_encoder_idx
        self.num_encoder_layers = num_encoder_layers
        self.pe_temperature = pe_temperature
        self.eval_spatial_size = eval_spatial_size
        self.out_channels = [hidden_dim for _ in range(len(in_channels))]
        self.out_strides = feat_strides

        # channel projection
        self.input_proj = nn.ModuleList()
        #1x1 Conv + BN 投影到 hidden_dim，输出统一通道数
        for in_channel in in_channels:
            proj = nn.Sequential(OrderedDict([
                    ('conv', nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False)),
                    ('norm', nn.BatchNorm2d(hidden_dim))
                ]))

            self.input_proj.append(proj) #三个不同尺度的特征在这里分别投影

        # encoder transformer单层
        encoder_layer = TransformerEncoderLayer(
            hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=enc_act
            )

        self.encoder = nn.ModuleList([
            TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers) for _ in range(len(use_encoder_idx))
        ])

        # top-down fpn融合低分辨率到高分辨率
        self.lateral_convs = nn.ModuleList()#更低分辨率
        self.fpn_blocks = nn.ModuleList()
        num_lateral = max(0, len(in_channels) - 1)
        for _ in range(num_lateral):
            # TODO, add activation for those lateral convs
            if version == 'dfine':
                self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1))
            else:
                self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1, act=act))
            self.fpn_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2, round(expansion * hidden_dim // 2), round(3 * depth_mult), act=act) \
                if version == 'dfine' else CSPLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion, bottletype=VGGBlock)
            )

        # 高频感知与空间依赖感知模块（用于横向连接） -- 与 HybridEncoder 保持一致的行为
        num_lateral = max(0, len(in_channels) - 1)#防止负数
        self.hfp_laterals = nn.ModuleList([
            HFP(hidden_dim, ratio=(0.20, 0.20), isdct=True) for _ in range(num_lateral)#0 (0.25, 0.25) 1 (0.20, 0.20)
        ])
       

        # bottom-up pan
        self.downsample_convs = nn.ModuleList()
        self.pan_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1):
            self.downsample_convs.append(
                nn.Sequential(SCDown(hidden_dim, hidden_dim, 3, 2, act=act)) \
                if version == 'dfine' else ConvNormLayer_fuse(hidden_dim, hidden_dim, 3, 2, act=act)
            )
            self.pan_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2, round(expansion * hidden_dim // 2), round(3 * depth_mult), act=act) \
                if version == 'dfine' else CSPLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion, bottletype=VGGBlock)
            )

        self._reset_parameters()

    def _reset_parameters(self):
        """
        为需要的 encoder 索引生成并缓存 2D sin-cos 位置编码（当指定了 `eval_spatial_size` 时）。
        这些位置编码会以属性形式保存为 `pos_embed{idx}` 以便重复使用，避免每次 forward 重建。
        """
        if self.eval_spatial_size:
            for idx in self.use_encoder_idx:
                stride = self.feat_strides[idx]
                pos_embed = self.build_2d_sincos_position_embedding(
                    self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
                    self.hidden_dim, self.pe_temperature)
                setattr(self, f'pos_embed{idx}', pos_embed)
                # self.register_buffer(f'pos_embed{idx}', pos_embed)

    @staticmethod
    def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
        """
        生成 2D sin-cos 位置编码（DETR 风格）。

        Args:
            w (int): x 方向格点数（宽）
            h (int): y 方向格点数（高）
            embed_dim (int): 嵌入维度（必须能被 4 整除）
            temperature (float): 频率基数

        Returns:
            Tensor: 位置编码张量，形状 [1, w*h, embed_dim]
        """
        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h = torch.arange(int(h), dtype=torch.float32)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
        assert embed_dim % 4 == 0, \
            'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1. / (temperature ** omega)

        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]

        return torch.cat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

    def forward(self, feats):
        """
        前向流程：
        1. 将输入多尺度特征通过逐层投影转换为统一隐藏维度；
        2. 在 `use_encoder_idx` 指定的尺度上执行 Transformer 编码器以增强上下文；
        3. 通过自顶向下 FPN 融合，随后通过自底向上 PAN 进一步融合并生成输出特征列表；

        Args:
            feats (list[Tensor]): backbone 输出的多尺度特征，顺序与 `in_channels` 一致

        Returns:
            list[Tensor]: 融合后的多尺度特征
        """
        assert len(feats) == len(self.in_channels)
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        # encoder
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]
                # VSSBlock expects channel-last [B, H, W, C]
                chlast = proj_feats[enc_ind].permute(0, 2, 3, 1).contiguous()
                # Do NOT add pos_embed for VSSBlock; call encoder directly
                memory: torch.Tensor = self.encoder[i](chlast)
                # restore to [B, C, H, W]
                proj_feats[enc_ind] = memory.permute(0, 3, 1, 2).reshape(-1, self.hidden_dim, h, w).contiguous()

        # broadcasting and fusion (top-down) with HFP
        inner_outs = [proj_feats[-1]]#最小分辨率队首

        num_lateral = max(0, len(self.in_channels) - 1)
        for idx in range(len(self.in_channels) - 1, 0, -1):#对应 idx = 2, 1
            k = len(self.in_channels) - 1 - idx#正序0，1  in_channels=[512, 1024, 2048]
            feat_heigh= inner_outs[0]
            feat_low = proj_feats[idx - 1]#idx-1 对应上一层更高分辨率层
            feat_heigh = self.lateral_convs[k](feat_heigh)
            inner_outs[0] = feat_heigh #始终代表“当前最高语义、最低分辨率的融合特征
            # apply HFP to the lateral (lower) feature
            processed_low = self.hfp_laterals[k](feat_low)
            #processed_low = self.lateral_convs[k](processed_low)
            # upsample higher feature
            upsample_feat = F.interpolate(feat_heigh, scale_factor=2., mode='bilinear')
            inner_out = self.fpn_blocks[k](torch.cat([upsample_feat, processed_low], dim=1))
            inner_outs.insert(0, inner_out)

        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_height = inner_outs[idx + 1]
            downsample_feat = self.downsample_convs[idx](feat_low)
            out = self.pan_blocks[idx](torch.cat([downsample_feat, feat_height], dim=1))
            outs.append(out)

        return outs
@register()
class HS2_HybridEncoder(nn.Module):#带有高频mamba融合

    __share__ = ['eval_spatial_size', ]

    def __init__(self,
                 in_channels=[512, 1024, 2048],
                 feat_strides=[8, 16, 32],
                 hidden_dim=256,
                 nhead=8,
                 dim_feedforward = 1024,
                 dropout=0.0,
                 enc_act='gelu',
                 use_encoder_idx=[2],
                 num_encoder_layers=1,
                 pe_temperature=10000,
                 expansion=1.0,
                 depth_mult=1.0,
                 act='silu',
                 eval_spatial_size=None,
                 version='dfine',
                 ):
        super().__init__()
        """
        HybridEncoder：混合型编码器与多尺度特征融合模块。

        功能：将 backbone 的多尺度特征投影到统一的隐藏维度，
        在指定尺度上执行 Transformer 编码器以增强上下文信息，
        然后通过自顶向下的 FPN 与自底向上的 PAN 路径融合特征并输出。
        """
        self.in_channels = in_channels
        self.feat_strides = feat_strides
        self.hidden_dim = hidden_dim
        self.use_encoder_idx = use_encoder_idx
        self.num_encoder_layers = num_encoder_layers
        self.pe_temperature = pe_temperature
        self.eval_spatial_size = eval_spatial_size
        self.out_channels = [hidden_dim for _ in range(len(in_channels))]
        self.out_strides = feat_strides

        # channel projection
        self.input_proj = nn.ModuleList()
        #1x1 Conv + BN 投影到 hidden_dim，输出统一通道数
        for in_channel in in_channels:
            proj = nn.Sequential(OrderedDict([
                    ('conv', nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False)),
                    ('norm', nn.BatchNorm2d(hidden_dim))
                ]))

            self.input_proj.append(proj) #三个不同尺度的特征在这里分别投影

        # encoder transformer单层
        encoder_layer = TransformerEncoderLayer(
            hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=enc_act
            )

        self.encoder = nn.ModuleList([
            TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers) for _ in range(len(use_encoder_idx))
        ])

        # top-down fpn融合低分辨率到高分辨率
        self.lateral_convs = nn.ModuleList()#更低分辨率
        self.fpn_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1, 0, -1):
            # TODO, add activation for those lateral convs
            if version == 'dfine':
                self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1))
            else:
                self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1, act=act))
            self.fpn_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2, round(expansion * hidden_dim // 2), round(3 * depth_mult), act=act) \
                if version == 'dfine' else CSPLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion, bottletype=VGGBlock)
            )

        # 高频感知与空间依赖感知模块（用于横向连接） -- 与 HybridEncoder 保持一致的行为
        num_lateral = max(0, len(in_channels) - 1)#防止负数
        self.hfp_laterals = nn.ModuleList([
            HFP2(hidden_dim, ratio=(0.20, 0.20), isdct=True) for _ in range(num_lateral)#0 (0.25, 0.25) 1 (0.20, 0.20)
        ])
       

        # bottom-up pan
        self.downsample_convs = nn.ModuleList()
        self.pan_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1):
            self.downsample_convs.append(
                nn.Sequential(SCDown(hidden_dim, hidden_dim, 3, 2, act=act)) \
                if version == 'dfine' else ConvNormLayer_fuse(hidden_dim, hidden_dim, 3, 2, act=act)
            )
            self.pan_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2, round(expansion * hidden_dim // 2), round(3 * depth_mult), act=act) \
                if version == 'dfine' else CSPLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion, bottletype=VGGBlock)
            )

        self._reset_parameters()

    def _reset_parameters(self):
        """
        为需要的 encoder 索引生成并缓存 2D sin-cos 位置编码（当指定了 `eval_spatial_size` 时）。
        这些位置编码会以属性形式保存为 `pos_embed{idx}` 以便重复使用，避免每次 forward 重建。
        """
        if self.eval_spatial_size:
            for idx in self.use_encoder_idx:
                stride = self.feat_strides[idx]
                pos_embed = self.build_2d_sincos_position_embedding(
                    self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
                    self.hidden_dim, self.pe_temperature)
                setattr(self, f'pos_embed{idx}', pos_embed)
                # self.register_buffer(f'pos_embed{idx}', pos_embed)

    @staticmethod
    def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
        """
        生成 2D sin-cos 位置编码（DETR 风格）。

        Args:
            w (int): x 方向格点数（宽）
            h (int): y 方向格点数（高）
            embed_dim (int): 嵌入维度（必须能被 4 整除）
            temperature (float): 频率基数

        Returns:
            Tensor: 位置编码张量，形状 [1, w*h, embed_dim]
        """
        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h = torch.arange(int(h), dtype=torch.float32)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
        assert embed_dim % 4 == 0, \
            'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1. / (temperature ** omega)

        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]

        return torch.cat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

    def forward(self, feats):
        """
        前向流程：
        1. 将输入多尺度特征通过逐层投影转换为统一隐藏维度；
        2. 在 `use_encoder_idx` 指定的尺度上执行 Transformer 编码器以增强上下文；
        3. 通过自顶向下 FPN 融合，随后通过自底向上 PAN 进一步融合并生成输出特征列表；

        Args:
            feats (list[Tensor]): backbone 输出的多尺度特征，顺序与 `in_channels` 一致

        Returns:
            list[Tensor]: 融合后的多尺度特征
        """
        assert len(feats) == len(self.in_channels)
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        # encoder
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]
                # flatten [B, C, H, W] to [B, HxW, C]
                src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
                if self.training or self.eval_spatial_size is None:
                    pos_embed = self.build_2d_sincos_position_embedding(
                        w, h, self.hidden_dim, self.pe_temperature).to(src_flatten.device)
                else:
                    pos_embed = getattr(self, f'pos_embed{enc_ind}', None).to(src_flatten.device)

                memory :torch.Tensor = self.encoder[i](src_flatten, pos_embed=pos_embed)
                proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()

        # broadcasting and fusion (top-down) with HFP
        inner_outs = [proj_feats[-1]]#最小分辨率队首

        num_lateral = max(0, len(self.in_channels) - 1)
        for idx in range(len(self.in_channels) - 1, 0, -1):#对应 idx = 2, 1
            k = len(self.in_channels) - 1 - idx#正序0，1  in_channels=[512, 1024, 2048]
            feat_heigh= inner_outs[0]
            feat_low = proj_feats[idx - 1]#idx-1 对应上一层更高分辨率层
            feat_heigh = self.lateral_convs[k](feat_heigh)
            inner_outs[0] = feat_heigh #始终代表“当前最高语义、最低分辨率的融合特征
            # apply HFP to the lateral (lower) feature
            processed_low = self.hfp_laterals[k](feat_low)
            #processed_low = self.lateral_convs[k](processed_low)
            # upsample higher feature
            upsample_feat = F.interpolate(feat_heigh, scale_factor=2., mode='bilinear')
            inner_out = self.fpn_blocks[k](torch.cat([upsample_feat, processed_low], dim=1))
            inner_outs.insert(0, inner_out)

        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_height = inner_outs[idx + 1]
            downsample_feat = self.downsample_convs[idx](feat_low)
            out = self.pan_blocks[idx](torch.cat([downsample_feat, feat_height], dim=1))
            outs.append(out)

        return outs
@register()
class HS3_HybridEncoder(nn.Module):#带有幅相特性SMSA融合
    
    __share__ = ['eval_spatial_size', ]

    def __init__(self,
                 in_channels=[512, 1024, 2048],
                 feat_strides=[8, 16, 32],
                 hidden_dim=256,
                 nhead=8,
                 dim_feedforward = 1024,
                 dropout=0.0,
                 enc_act='gelu',
                 use_encoder_idx=[2],
                 num_encoder_layers=1,
                 pe_temperature=10000,
                 expansion=1.0,
                 depth_mult=1.0,
                 act='silu',
                 eval_spatial_size=None,
                 version='dfine',
                 use_dcca=True,
                 dcca_ratio=(0.20, 0.20),
                 ai2_region='off',
                 ai2_allpass=False,
                 ):
        super().__init__()
        """
        HybridEncoder：混合型编码器与多尺度特征融合模块。

        功能：将 backbone 的多尺度特征投影到统一的隐藏维度，
        在指定尺度上执行 Transformer 编码器以增强上下文信息，
        然后通过自顶向下的 FPN 与自底向上的 PAN 路径融合特征并输出。

        Revision switches:
        - use_dcca: when False, the two DCCA lateral modules are replaced by
          nn.Identity so the encoder is structurally identical except for DCCA.
        - dcca_ratio: (r_h, r_w) frequency-mask ratio passed to DCCA.
        """
        self.in_channels = in_channels
        self.feat_strides = feat_strides
        self.hidden_dim = hidden_dim
        self.use_encoder_idx = use_encoder_idx
        self.num_encoder_layers = num_encoder_layers
        self.pe_temperature = pe_temperature
        self.eval_spatial_size = eval_spatial_size
        self.out_channels = [hidden_dim for _ in range(len(in_channels))]
        self.out_strides = feat_strides
        self.use_dcca = bool(use_dcca)
        self.dcca_ratio = tuple(dcca_ratio) if dcca_ratio is not None else (0.20, 0.20)

        # channel projection
        self.input_proj = nn.ModuleList()
        #1x1 Conv + BN 投影到 hidden_dim，输出统一通道数
        for in_channel in in_channels:
            proj = nn.Sequential(OrderedDict([
                    ('conv', nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False)),
                    ('norm', nn.BatchNorm2d(hidden_dim))
                ]))

            self.input_proj.append(proj) #三个不同尺度的特征在这里分别投影

        # encoder transformer单层
        encoder_layer = TransformerEncoderLayer(
            hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=enc_act
            )
        
        self.encoder = nn.ModuleList([
            TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers) for _ in range(len(use_encoder_idx))
        ])

        # top-down fpn融合低分辨率到高分辨率
        self.lateral_convs = nn.ModuleList()#更低分辨率
        self.fpn_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1, 0, -1):
            # TODO, add activation for those lateral convs
            if version == 'dfine':
                self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1))
            else:
                self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1, act=act))
            self.fpn_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2, round(expansion * hidden_dim // 2), round(3 * depth_mult), act=act) \
                if version == 'dfine' else CSPLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion, bottletype=VGGBlock)
            )

        # 在所有横向阶段使用 DctSpatialInteraction_fft_SMSA
        num_lateral = max(0, len(in_channels) - 1)
        if self.use_dcca:
            self.hfp_laterals = nn.ModuleList([
                DctSpatialInteraction_fft_SMSA(hidden_dim, ratio=self.dcca_ratio) for _ in range(num_lateral)
            ])
        else:
            # DCCA ablation control: keep module path so forward code is unchanged.
            self.hfp_laterals = nn.ModuleList([nn.Identity() for _ in range(num_lateral)])

        if ai2_region not in ('off', 'aux', 'unsup', 'residual', 'full', 'mean'):
            raise ValueError('Unknown AI2 region mode')
        self.ai2_region = ai2_region
        self.ai2_supervised = ai2_region in ('aux', 'residual', 'full', 'mean')
        self.ai2_scale = 1.0  # evaluation intervention only
        if ai2_region != 'off' or ai2_allpass:
            if not self.use_dcca or list(feat_strides) != [8, 16, 32] or num_lateral != 2:
                raise ValueError('AI2 requires DCCA on C3/C4')
            if ai2_allpass:
                self.hfp_laterals[1].fft.ratio = (0., 0.)
            if ai2_region != 'off':
                from .ai2_region import RegionHead
                self.region_head = RegionHead(hidden_dim)
       

        # bottom-up pan
        self.downsample_convs = nn.ModuleList()
        self.pan_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1):
            self.downsample_convs.append(
                nn.Sequential(SCDown(hidden_dim, hidden_dim, 3, 2, act=act)) \
                if version == 'dfine' else ConvNormLayer_fuse(hidden_dim, hidden_dim, 3, 2, act=act)
            )
            self.pan_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2, round(expansion * hidden_dim // 2), round(3 * depth_mult), act=act) \
                if version == 'dfine' else CSPLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion, bottletype=VGGBlock)
            )

        self._reset_parameters()

    def _reset_parameters(self):
        """
        为需要的 encoder 索引生成并缓存 2D sin-cos 位置编码（当指定了 `eval_spatial_size` 时）。
        这些位置编码会以属性形式保存为 `pos_embed{idx}` 以便重复使用，避免每次 forward 重建。
        """
        if self.eval_spatial_size:
            for idx in self.use_encoder_idx:
                stride = self.feat_strides[idx]
                pos_embed = self.build_2d_sincos_position_embedding(
                    self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
                    self.hidden_dim, self.pe_temperature)
                setattr(self, f'pos_embed{idx}', pos_embed)
                # self.register_buffer(f'pos_embed{idx}', pos_embed)

    @staticmethod
    def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
        """
        生成 2D sin-cos 位置编码（DETR 风格）。

        Args:
            w (int): x 方向格点数（宽）
            h (int): y 方向格点数（高）
            embed_dim (int): 嵌入维度（必须能被 4 整除）
            temperature (float): 频率基数

        Returns:
            Tensor: 位置编码张量，形状 [1, w*h, embed_dim]
        """
        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h = torch.arange(int(h), dtype=torch.float32)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
        assert embed_dim % 4 == 0, \
            'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1. / (temperature ** omega)

        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]

        return torch.cat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

    def forward(self, feats):
        """
        前向流程：
        1. 将输入多尺度特征通过逐层投影转换为统一隐藏维度；
        2. 在 `use_encoder_idx` 指定的尺度上执行 Transformer 编码器以增强上下文；
        3. 通过自顶向下 FPN 融合，随后通过自底向上 PAN 进一步融合并生成输出特征列表；

        Args:
            feats (list[Tensor]): backbone 输出的多尺度特征，顺序与 `in_channels` 一致

        Returns:
            list[Tensor]: 融合后的多尺度特征
        """
        assert len(feats) == len(self.in_channels)
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        # encoder
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]
                # flatten [B, C, H, W] to [B, HxW, C]
                src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
                if self.training or self.eval_spatial_size is None:
                    pos_embed = self.build_2d_sincos_position_embedding(
                        w, h, self.hidden_dim, self.pe_temperature).to(src_flatten.device)
                else:
                    pos_embed = getattr(self, f'pos_embed{enc_ind}', None).to(src_flatten.device)

                memory :torch.Tensor = self.encoder[i](src_flatten, pos_embed=pos_embed)
                proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()

        # broadcasting and fusion (top-down) with HFP
        inner_outs = [proj_feats[-1]]#最小分辨率队首

        for idx in range(len(self.in_channels) - 1, 0, -1):#对应 idx = 2, 1
            k = len(self.in_channels) - 1 - idx#正序0，1  in_channels=[512, 1024, 2048]
            feat_heigh= inner_outs[0]
            feat_low = proj_feats[idx - 1]#idx-1 对应上一层更高分辨率层
            feat_heigh = self.lateral_convs[k](feat_heigh)
            inner_outs[0] = feat_heigh #始终代表“当前最高语义、最低分辨率的融合特征
            # apply HFP to the lateral (lower) feature
            if idx == 1 and (self.ai2_region != 'off' or self.ai2_scale != 1.):
                from .ai2_region import apply_c3
                if self.ai2_scale != 1. and (self.training or self.ai2_region != 'off'):
                    raise ValueError('Scale probe requires ungated evaluation')
                processed_low, region_z = apply_c3(
                    self.hfp_laterals[k].fft, feat_low, getattr(self, 'region_head', None),
                    self.ai2_region, self.ai2_scale)
            else:
                processed_low = self.hfp_laterals[k](feat_low)
            upsample_feat = F.interpolate(feat_heigh, scale_factor=2., mode='bilinear')
            inner_out = self.fpn_blocks[k](torch.cat([upsample_feat, processed_low], dim=1))
            inner_outs.insert(0, inner_out)

        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_height = inner_outs[idx + 1]
            downsample_feat = self.downsample_convs[idx](feat_low)
            out = self.pan_blocks[idx](torch.cat([downsample_feat, feat_height], dim=1))
            outs.append(out)

        if self.training and self.ai2_supervised:
            return outs, region_z
        return outs
''' @register()
class HS3_HybridEncoderwithMamba(nn.Module):#带有幅相特性SMSA融合同时使用Mamba2EncoderLayer
    
    __share__ = ['eval_spatial_size', ]

    def __init__(self,
                 in_channels=[512, 1024, 2048],
                 feat_strides=[8, 16, 32],
                 hidden_dim=256,
                 nhead=8,
                 dim_feedforward = 1024,
                 dropout=0.0,
                 enc_act='gelu',
                 use_encoder_idx=[2],
                 num_encoder_layers=1,
                 pe_temperature=10000,
                 expansion=1.0,
                 depth_mult=1.0,
                 act='silu',
                 eval_spatial_size=None,
                 version='dfine',
                 ):
        super().__init__()
    """
        HybridEncoder：混合型编码器与多尺度特征融合模块。

        功能：将 backbone 的多尺度特征投影到统一的隐藏维度，
        在指定尺度上执行 Transformer 编码器以增强上下文信息，
        然后通过自顶向下的 FPN 与自底向上的 PAN 路径融合特征并输出。
    """
        self.in_channels = in_channels
        self.feat_strides = feat_strides
        self.hidden_dim = hidden_dim
        self.use_encoder_idx = use_encoder_idx
        self.num_encoder_layers = num_encoder_layers
        self.pe_temperature = pe_temperature
        self.eval_spatial_size = eval_spatial_size
        self.out_channels = [hidden_dim for _ in range(len(in_channels))]
        self.out_strides = feat_strides
        #0.579
        #self.encoder_proj = nn.Conv2d(self.hidden_dim*2, self.hidden_dim, kernel_size=1)
        # channel projection
        self.input_proj = nn.ModuleList()
        #1x1 Conv + BN 投影到 hidden_dim，输出统一通道数
        for in_channel in in_channels:
            proj = nn.Sequential(OrderedDict([
                    ('conv', nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False)),
                    ('norm', nn.BatchNorm2d(hidden_dim))
                ]))

            self.input_proj.append(proj) #三个不同尺度的特征在这里分别投影

        #0.579
        # encoder_layer = VSSBlock(
        #     hidden_dim=hidden_dim*2,#原为一
        #     drop_path=dropout,
        #     norm_layer=nn.LayerNorm,
        #     channel_first=False,
        #     # SSM args: configure to use m0 implementation
        #     ssm_d_state=16,
        #     ssm_ratio=2.0,
        #     ssm_dt_rank="auto",
        #     ssm_act_layer=nn.SiLU,
        #     ssm_conv=3,
        #     ssm_conv_bias=True,
        #     ssm_drop_rate=dropout,
        #     ssm_init="v0",
        #     forward_type="v2",
        # )
        encoder_layer = VSSBlock(
            hidden_dim=hidden_dim,#D原为一
            drop_path=dropout,
            norm_layer=nn.LayerNorm,
            channel_first=False,
            # SSM args: configure to use m0 implementation
            ssm_d_state=4,#N原为16 设4 map0.587 再设state=8 ssm_ratio1.5map0.578
            ssm_ratio=2,#元素数量相对于状态维度的比例，原为2.0 设1.5
            ssm_dt_rank="auto",
            ssm_act_layer=nn.SiLU,
            ssm_conv=3,
            ssm_conv_bias=True,
            ssm_drop_rate=dropout,
            ssm_init="v0",
            forward_type="v2",

            mlp_ratio=4.0,
            mlp_act_layer=nn.GELU,
            gmlp=False,
            
        )
        # wrap VSSBlock with adapter so TransformerEncoder can call it
        encoder_layer = VSSBlockAdapter(encoder_layer)
        self.encoder = nn.ModuleList([
            TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers) for _ in range(len(use_encoder_idx))
        ])
        # register patch_embed once; do not recreate in forward
        self.encoder_patch_embed = nn.ModuleList([
            self._make_patch_embed(
                in_chans=self.hidden_dim,
                embed_dim=self.hidden_dim,
                channel_first=False,
            )
            for _ in range(len(use_encoder_idx))
        ])

        # top-down fpn融合低分辨率到高分辨率
        self.lateral_convs = nn.ModuleList()#更低分辨率
        self.fpn_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1, 0, -1):
            # TODO, add activation for those lateral convs
            if version == 'dfine':
                self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1))
            else:
                self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1, act=act))
            self.fpn_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2, round(expansion * hidden_dim // 2), round(3 * depth_mult), act=act) \
                if version == 'dfine' else CSPLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion, bottletype=VGGBlock)
            )

        # 在所有横向阶段使用 DctSpatialInteraction_fft_SMSA
        num_lateral = max(0, len(in_channels) - 1)
        self.hfp_laterals = nn.ModuleList([
            DctSpatialInteraction_fft_SMSA(hidden_dim) for _ in range(num_lateral)
        ])
       

        # bottom-up pan
        self.downsample_convs = nn.ModuleList()
        self.pan_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1):
            self.downsample_convs.append(
                nn.Sequential(SCDown(hidden_dim, hidden_dim, 3, 2, act=act)) \
                if version == 'dfine' else ConvNormLayer_fuse(hidden_dim, hidden_dim, 3, 2, act=act)
            )
            self.pan_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2, round(expansion * hidden_dim // 2), round(3 * depth_mult), act=act) \
                if version == 'dfine' else CSPLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion, bottletype=VGGBlock)
            )

     
    @staticmethod
    def _make_patch_embed(in_chans=3, embed_dim=96, patch_size=1, patch_norm=True, norm_layer=nn.LayerNorm, channel_first=False):#v2是patch_size=4，0.588略好 patch_size=2 0.559 v3是patch_size=4
        # if channel first, then Norm and Output are both channel_first
        return nn.Sequential(
            nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True),
            (nn.Identity() if channel_first else Permute(0, 2, 3, 1)),#默认channel_last[b,h.w.c]
            (norm_layer(embed_dim) if patch_norm else nn.Identity()),
        )


    def forward(self, feats):
        ”“”
        前向流程：
        1. 将输入多尺度特征通过逐层投影转换为统一隐藏维度；
        2. 在 `use_encoder_idx` 指定的尺度上执行 Transformer 编码器以增强上下文；
        3. 通过自顶向下 FPN 融合，随后通过自底向上 PAN 进一步融合并生成输出特征列表；

        Args:
            feats (list[Tensor]): backbone 输出的多尺度特征，顺序与 `in_channels` 一致

        Returns:
            list[Tensor]: 融合后的多尺度特征
        “”“
        assert len(feats) == len(self.in_channels)
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        # encoder 0.579
        # if self.num_encoder_layers > 0:
        #     for i, enc_ind in enumerate(self.use_encoder_idx):
        #         patch_embed = self._make_patch_embed(in_chans=self.hidden_dim, embed_dim=self.hidden_dim*2, channel_first=False)
        #         patch_embed = patch_embed.to(proj_feats[enc_ind].device)
        #         enc_patch = patch_embed(proj_feats[enc_ind]) # [B,C H, W, ]
        #         h, w = enc_patch.shape[1:3]
        #         #enc_patch = enc_patch.permute(0, 2, 3, 1)# [B, , H, W C]
        #         memory :torch.Tensor = self.encoder[i](enc_patch)
        #         # 先回到 [B, hidden_dim*2, H, W]，再用1x1卷积降回hidden_dim
        #         memory = memory.permute(0, 3, 1, 2).reshape(-1, self.hidden_dim*2, h, w).contiguous()
        #         # if not hasattr(self, 'encoder_proj'):
        #         #     self.encoder_proj = nn.Conv2d(self.hidden_dim*2, self.hidden_dim, kernel_size=1).to(memory.device)
        #         proj_feats[enc_ind] = self.encoder_proj(memory)
        
        
        # encoder 
        if self.num_encoder_layers > 0:
             for i, enc_ind in enumerate(self.use_encoder_idx):
                 enc_patch = self.encoder_patch_embed[i](proj_feats[enc_ind]) # [B,C,H,W]to[B, H, W,C ]
                 h, w = enc_patch.shape[1:3]
                 #enc_patch = enc_patch.permute(0, 2, 3, 1)# [B, H, W, C]
                 memory :torch.Tensor = self.encoder[i](enc_patch)
                
                 proj_feats[enc_ind]= memory.permute(0, 3, 1, 2).reshape(-1, self.hidden_dim, h, w).contiguous()
                 
                 
        # broadcasting and fusion (top-down) with HFP
        inner_outs = [proj_feats[-1]]#最小分辨率队首
            
        for idx in range(len(self.in_channels) - 1, 0, -1):#对应 idx = 2, 1
            k = len(self.in_channels) - 1 - idx#正序0，1  in_channels=[512, 1024, 2048]
            feat_heigh= inner_outs[0]
            feat_low = proj_feats[idx - 1]#idx-1 对应上一层更高分辨率层
            feat_heigh = self.lateral_convs[k](feat_heigh)
            inner_outs[0] = feat_heigh #始终代表“当前最高语义、最低分辨率的融合特征
            # apply HFP to the lateral (lower) feature
            processed_low = self.hfp_laterals[k](feat_low)
            #processed_low = self.lateral_convs[k](processed_low)
            # upsample higher feature, 保证空间尺寸完全一致
            upsample_feat = F.interpolate(feat_heigh, size=processed_low.shape[2:], mode='bilinear')
            inner_out = self.fpn_blocks[k](torch.cat([upsample_feat, processed_low], dim=1))
            inner_outs.insert(0, inner_out)

        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_height = inner_outs[idx + 1]
            
            downsample_feat = self.downsample_convs[idx](feat_low)
            feat_height = F.interpolate(feat_height, size=downsample_feat.shape[2:], mode='bilinear')
            out = self.pan_blocks[idx](torch.cat([downsample_feat, feat_height], dim=1))
            outs.append(out)

        return outs
@register()
class HS3_HybridEncoderwithMamba2(nn.Module):#带有幅相特性SMSA融合
    
    __share__ = ['eval_spatial_size', ]

    def __init__(self,
                 in_channels=[512, 1024, 2048],
                 feat_strides=[8, 16, 32],
                 hidden_dim=256,
                 nhead=8,
                 dim_feedforward = 1024,
                 dropout=0.1,
                 enc_act='gelu',
                 use_encoder_idx=[2],
                 num_encoder_layers=1,
                 pe_temperature=10000,
                 expansion=1.0,
                 depth_mult=1.0,
                 act='silu',
                 eval_spatial_size=None,
                 version='dfine',
                 ):
        super().__init__()
        """
        HybridEncoder：混合型编码器与多尺度特征融合模块。

        功能：将 backbone 的多尺度特征投影到统一的隐藏维度，
        在指定尺度上执行 Transformer 编码器以增强上下文信息，
        然后通过自顶向下的 FPN 与自底向上的 PAN 路径融合特征并输出。
        """
        self.in_channels = in_channels
        self.feat_strides = feat_strides
        self.hidden_dim = hidden_dim
        self.use_encoder_idx = use_encoder_idx
        self.num_encoder_layers = num_encoder_layers
        self.pe_temperature = pe_temperature
        self.eval_spatial_size = eval_spatial_size
        self.out_channels = [hidden_dim for _ in range(len(in_channels))]
        self.out_strides = feat_strides

        # channel projection
        self.input_proj = nn.ModuleList()
        #1x1 Conv + BN 投影到 hidden_dim，输出统一通道数
        for in_channel in in_channels:
            proj = nn.Sequential(OrderedDict([
                    ('conv', nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False)),
                    ('norm', nn.BatchNorm2d(hidden_dim))
                ]))

            self.input_proj.append(proj) #三个不同尺度的特征在这里分别投影

        # mamba2 单层
        encoder_layer = VSSBlock(
            hidden_dim=hidden_dim,#D原为一
            drop_path=dropout,
            norm_layer=nn.LayerNorm,
            channel_first=False,
            # SSM args: configure to use m0 implementation
            ssm_d_state=4,#N原为16 设4 map0.587 再设state=8 ssm_ratio1.5map0.578  mamba2 4 0.608 8 0.603 64+noz 0.582
            ssm_ratio=2.0,#元素数量相对于状态维度的比例，原为2.0 设1.5
            ssm_dt_rank="auto",
            ssm_act_layer=nn.SiLU,

            ssm_conv=3,
            ssm_conv_bias=True,
            ssm_drop_rate=dropout,
            ssm_init="v2",
            forward_type="m0",
            gmlp=False,
        )
        encoder_layer = VSSBlockAdapter(encoder_layer)
        self.encoder = nn.ModuleList([
            TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers) for _ in range(len(use_encoder_idx))
        ])
         # register patch_embed once; do not recreate in forward
        self.encoder_patch_embed = nn.ModuleList([
            self._make_patch_embed(
                in_chans=self.hidden_dim,
                embed_dim=self.hidden_dim,
                channel_first=False,
            )
            for _ in range(len(use_encoder_idx))
        ])
        # top-down fpn融合低分辨率到高分辨率
        self.lateral_convs = nn.ModuleList()#更低分辨率
        self.fpn_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1, 0, -1):
            # TODO, add activation for those lateral convs
            if version == 'dfine':
                self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1))
            else:
                self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1, act=act))
            self.fpn_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2, round(expansion * hidden_dim // 2), round(3 * depth_mult), act=act) \
                if version == 'dfine' else CSPLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion, bottletype=VGGBlock)
            )

        # 在所有横向阶段使用 DctSpatialInteraction_fft_SMSA
        num_lateral = max(0, len(in_channels) - 1)
        self.hfp_laterals = nn.ModuleList([
            DctSpatialInteraction_fft_SMSA(hidden_dim) for _ in range(num_lateral)
        ])
       

        # bottom-up pan
        self.downsample_convs = nn.ModuleList()
        self.pan_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1):
            self.downsample_convs.append(
                nn.Sequential(SCDown(hidden_dim, hidden_dim, 3, 2, act=act)) \
                if version == 'dfine' else ConvNormLayer_fuse(hidden_dim, hidden_dim, 3, 2, act=act)
            )
            self.pan_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2, round(expansion * hidden_dim // 2), round(3 * depth_mult), act=act) \
                if version == 'dfine' else CSPLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion, bottletype=VGGBlock)
            )
 
    #     self._reset_parameters()

    # def _reset_parameters(self):
    #     """
    #     为需要的 encoder 索引生成并缓存 2D sin-cos 位置编码（当指定了 `eval_spatial_size` 时）。
    #     这些位置编码会以属性形式保存为 `pos_embed{idx}` 以便重复使用，避免每次 forward 重建。
    #     """
    #     if self.eval_spatial_size:
    #         for idx in self.use_encoder_idx:
    #             stride = self.feat_strides[idx]
    #             pos_embed = self.build_2d_sincos_position_embedding(
    #                 self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
    #                 self.hidden_dim, self.pe_temperature)
    #             setattr(self, f'pos_embed{idx}', pos_embed)
    #             # self.register_buffer(f'pos_embed{idx}', pos_embed)

    @staticmethod
    def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
        """
        生成 2D sin-cos 位置编码（DETR 风格）。

        Args:
            w (int): x 方向格点数（宽）
            h (int): y 方向格点数（高）
            embed_dim (int): 嵌入维度（必须能被 4 整除）
            temperature (float): 频率基数

        Returns:
            Tensor: 位置编码张量，形状 [1, w*h, embed_dim]
        """
        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h = torch.arange(int(h), dtype=torch.float32)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
        assert embed_dim % 4 == 0, \
            'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1. / (temperature ** omega)

        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]

        return torch.cat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]
    @staticmethod
    def _make_patch_embed(in_chans=3, embed_dim=96, patch_size=1, patch_norm=True, norm_layer=nn.LayerNorm, channel_first=False):#v2是patch_size=4，0.588略好 patch_size=2 0.559 v3是patch_size=4
        # if channel first, then Norm and Output are both channel_first
        return nn.Sequential(
            nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True),
            (nn.Identity() if channel_first else Permute(0, 2, 3, 1)),#默认channel_last[b,h.w.c]
            (norm_layer(embed_dim) if patch_norm else nn.Identity()),
        )

    def forward(self, feats):
        """
        前向流程：
        1. 将输入多尺度特征通过逐层投影转换为统一隐藏维度；
        2. 在 `use_encoder_idx` 指定的尺度上执行 Transformer 编码器以增强上下文；
        3. 通过自顶向下 FPN 融合，随后通过自底向上 PAN 进一步融合并生成输出特征列表；

        Args:
            feats (list[Tensor]): backbone 输出的多尺度特征，顺序与 `in_channels` 一致

        Returns:
            list[Tensor]: 融合后的多尺度特征
        """
        assert len(feats) == len(self.in_channels)
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        # encoder
        if self.num_encoder_layers > 0:
             for i, enc_ind in enumerate(self.use_encoder_idx):
                 enc_patch = self.encoder_patch_embed[i](proj_feats[enc_ind]) # [B,C,H,W]to[B, H, W,C ]
                 h, w = enc_patch.shape[1:3]
                 #enc_patch = enc_patch.permute(0, 2, 3, 1)# [B, H, W, C]
                 memory :torch.Tensor = self.encoder[i](enc_patch)
                 proj_feats[enc_ind]= memory.permute(0, 3, 1, 2).reshape(-1, self.hidden_dim, h, w).contiguous()
                 
                 
        # broadcasting and fusion (top-down) with HFP
        inner_outs = [proj_feats[-1]]#最小分辨率队首

        for idx in range(len(self.in_channels) - 1, 0, -1):#对应 idx = 2, 1
            k = len(self.in_channels) - 1 - idx#正序0，1  in_channels=[512, 1024, 2048]
            feat_heigh= inner_outs[0]
            feat_low = proj_feats[idx - 1]#idx-1 对应上一层更高分辨率层
            feat_heigh = self.lateral_convs[k](feat_heigh)
            inner_outs[0] = feat_heigh #始终代表“当前最高语义、最低分辨率的融合特征
            # apply HFP to the lateral (lower) feature
            processed_low = self.hfp_laterals[k](feat_low)
            #processed_low = self.lateral_convs[k](processed_low)
            # upsample higher feature
            upsample_feat = F.interpolate(feat_heigh, scale_factor=2., mode='bilinear')
            inner_out = self.fpn_blocks[k](torch.cat([upsample_feat, processed_low], dim=1))
            inner_outs.insert(0, inner_out)

        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_height = inner_outs[idx + 1]
            downsample_feat = self.downsample_convs[idx](feat_low)
            out = self.pan_blocks[idx](torch.cat([downsample_feat, feat_height], dim=1))
            outs.append(out)

        return outs
"""
@register()
class HS_HybridEncoder(nn.Module):
    __share__ = ['eval_spatial_size', ]

    def __init__(self,
                 in_channels=[512, 1024, 2048],
                 feat_strides=[8, 16, 32],
                 hidden_dim=256,
                 nhead=8,
                 dim_feedforward = 1024,
                 dropout=0.0,
                 enc_act='gelu',
                 use_encoder_idx=[2],
                 num_encoder_layers=1,
                 pe_temperature=10000,
                 expansion=1.0,
                 depth_mult=1.0,
                 act='silu',
                 eval_spatial_size=None,
                 version='dfine',
                 ):
        super().__init__()
        """
        HybridEncoder：混合型编码器与多尺度特征融合模块。

        功能：将 backbone 的多尺度特征投影到统一的隐藏维度，
        在指定尺度上执行 Transformer 编码器以增强上下文信息，
        然后通过自顶向下的 FPN 与自底向上的 PAN 路径融合特征并输出。
        """
        self.in_channels = in_channels
        self.feat_strides = feat_strides
        self.hidden_dim = hidden_dim
        self.use_encoder_idx = use_encoder_idx
        self.num_encoder_layers = num_encoder_layers
        self.pe_temperature = pe_temperature
        self.eval_spatial_size = eval_spatial_size
        self.out_channels = [hidden_dim for _ in range(len(in_channels))]
        self.out_strides = feat_strides

        # channel projection
        self.input_proj = nn.ModuleList()
        #1x1 Conv + BN 投影到 hidden_dim，输出统一通道数
        for in_channel in in_channels:
            proj = nn.Sequential(OrderedDict([
                    ('conv', nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False)),
                    ('norm', nn.BatchNorm2d(hidden_dim))
                ]))

            self.input_proj.append(proj) #三个不同尺度的特征在这里分别投影

        # encoder transformer单层
        encoder_layer = TransformerEncoderLayer(
            hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=enc_act
            )

        self.encoder = nn.ModuleList([
            TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers) for _ in range(len(use_encoder_idx))
        ])

        # top-down fpn融合低分辨率到高分辨率
        self.lateral_convs = nn.ModuleList()#更低分辨率
        self.fpn_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1, 0, -1):
            # TODO, add activation for those lateral convs
            if version == 'dfine':
                self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1))
            else:
                self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1, act=act))
            self.fpn_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2, round(expansion * hidden_dim // 2), round(3 * depth_mult), act=act) \
                if version == 'dfine' else CSPLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion, bottletype=VGGBlock)
            )

        # 高频感知与空间依赖感知模块（用于横向连接） -- 与 HybridEncoder 保持一致的行为
        num_lateral = max(0, len(in_channels) - 1)
        self.hfp_laterals = nn.ModuleList([
            HFP(hidden_dim, ratio=(0.25, 0.25), isdct=True) for _ in range(num_lateral)
        ])
        if num_lateral - 1 > 0:
            self.sdp_pairs = nn.ModuleList([
                SDP(dim=hidden_dim) for _ in range(num_lateral - 1)
            ])
        else:
            self.sdp_pairs = nn.ModuleList()

        # bottom-up pan
        self.downsample_convs = nn.ModuleList()
        self.pan_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1):
            self.downsample_convs.append(
                nn.Sequential(SCDown(hidden_dim, hidden_dim, 3, 2, act=act)) \
                if version == 'dfine' else ConvNormLayer_fuse(hidden_dim, hidden_dim, 3, 2, act=act)
            )
            self.pan_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2, round(expansion * hidden_dim // 2), round(3 * depth_mult), act=act) \
                if version == 'dfine' else CSPLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion, bottletype=VGGBlock)
            )

        self._reset_parameters()

    def _reset_parameters(self):
        """
        为需要的 encoder 索引生成并缓存 2D sin-cos 位置编码（当指定了 `eval_spatial_size` 时）。
        这些位置编码会以属性形式保存为 `pos_embed{idx}` 以便重复使用，避免每次 forward 重建。
        """
        if self.eval_spatial_size:
            for idx in self.use_encoder_idx:
                stride = self.feat_strides[idx]
                pos_embed = self.build_2d_sincos_position_embedding(
                    self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
                    self.hidden_dim, self.pe_temperature)
                setattr(self, f'pos_embed{idx}', pos_embed)
                # self.register_buffer(f'pos_embed{idx}', pos_embed)

    @staticmethod
    def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
        """
        生成 2D sin-cos 位置编码（DETR 风格）。

        Args:
            w (int): x 方向格点数（宽）
            h (int): y 方向格点数（高）
            embed_dim (int): 嵌入维度（必须能被 4 整除）
            temperature (float): 频率基数

        Returns:
            Tensor: 位置编码张量，形状 [1, w*h, embed_dim]
        """
        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h = torch.arange(int(h), dtype=torch.float32)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
        assert embed_dim % 4 == 0, \
            'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1. / (temperature ** omega)

        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]

        return torch.cat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

    def forward(self, feats):
        """
        前向流程：
        1. 将输入多尺度特征通过逐层投影转换为统一隐藏维度；
        2. 在 `use_encoder_idx` 指定的尺度上执行 Transformer 编码器以增强上下文；
        3. 通过自顶向下 FPN 融合，随后通过自底向上 PAN 进一步融合并生成输出特征列表；

        Args:
            feats (list[Tensor]): backbone 输出的多尺度特征，顺序与 `in_channels` 一致

        Returns:
            list[Tensor]: 融合后的多尺度特征
        """
        assert len(feats) == len(self.in_channels)
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        # encoder
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]
                # flatten [B, C, H, W] to [B, HxW, C]
                src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
                if self.training or self.eval_spatial_size is None:
                    pos_embed = self.build_2d_sincos_position_embedding(
                        w, h, self.hidden_dim, self.pe_temperature).to(src_flatten.device)
                else:
                    pos_embed = getattr(self, f'pos_embed{enc_ind}', None).to(src_flatten.device)

                memory :torch.Tensor = self.encoder[i](src_flatten, pos_embed=pos_embed)
                proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()

        # broadcasting and fusion (top-down) with HFP and conditional SDP
        inner_outs = [proj_feats[-1]]
        num_lateral = max(0, len(self.in_channels) - 1)
        for idx in range(len(self.in_channels) - 1, 0, -1):
            k = len(self.in_channels) - 1 - idx
            feat_heigh = inner_outs[0]
            feat_low = proj_feats[idx - 1]
            feat_heigh = self.lateral_convs[k](feat_heigh)
            inner_outs[0] = feat_heigh

            # apply HFP to the lateral (lower) feature
            processed_low = self.hfp_laterals[k](feat_low)

            # upsample higher feature
            upsample_feat = F.interpolate(feat_heigh, scale_factor=2., mode='nearest')

            """ # apply SDP between processed low and upsampled high except for the last lateral
            if k < num_lateral - 1 and len(self.sdp_pairs) > 0:
                # choose patch sizes that divide the spatial dims to avoid einops shape errors
                h_l, w_l = processed_low.shape[2], processed_low.shape[3]
                ph = min(8, h_l)
                while ph > 1 and (h_l % ph) != 0:
                    ph -= 1
                pw = min(8, w_l)
                while pw > 1 and (w_l % pw) != 0:
                    pw -= 1
                processed_low = self.sdp_pairs[k](processed_low, upsample_feat, [ph, pw]) """

            inner_out = self.fpn_blocks[k](torch.cat([upsample_feat, processed_low], dim=1))
            inner_outs.insert(0, inner_out)

        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_height = inner_outs[idx + 1]
            downsample_feat = self.downsample_convs[idx](feat_low)
            out = self.pan_blocks[idx](torch.cat([downsample_feat, feat_height], dim=1))
            outs.append(out)

        return outs
    
@register()
class MAMBA2M0_HybridEncoder(nn.Module):
    __share__ = ['eval_spatial_size', ]

    def __init__(self,
                 in_channels=[512, 1024, 2048],
                 feat_strides=[8, 16, 32],
                 hidden_dim=256,
                 nhead=8,
                 dim_feedforward = 1024,
                 dropout=0.0,
                 enc_act='gelu',
                 use_encoder_idx=[2],
                 num_encoder_layers=1,
                 pe_temperature=10000,
                 expansion=1.0,
                 depth_mult=1.0,
                 act='silu',
                 eval_spatial_size=None,
                 version='dfine',
                 ):
        super().__init__()
        """
        HybridEncoder：混合型编码器与多尺度特征融合模块。

        功能：将 backbone 的多尺度特征投影到统一的隐藏维度，
        在指定尺度上执行 Transformer 编码器以增强上下文信息，
        然后通过自顶向下的 FPN 与自底向上的 PAN 路径融合特征并输出。
        """
        self.in_channels = in_channels
        self.feat_strides = feat_strides
        self.hidden_dim = hidden_dim
        self.use_encoder_idx = use_encoder_idx
        self.num_encoder_layers = num_encoder_layers
        self.pe_temperature = pe_temperature
        self.eval_spatial_size = eval_spatial_size
        self.out_channels = [hidden_dim for _ in range(len(in_channels))]
        self.out_strides = feat_strides

        # channel projection
        self.input_proj = nn.ModuleList()
        for in_channel in in_channels:
            proj = nn.Sequential(OrderedDict([
                    ('conv', nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False)),
                    ('norm', nn.BatchNorm2d(hidden_dim))
                ]))

            self.input_proj.append(proj)

        # encoder transformer: use Mamba2 adapter for MAMBA variant
        # Create a separate encoder template per encoder index so we can pre-init SSMs
        encoder_templates = []
        for idx in self.use_encoder_idx:
            layer = SS2DEncoderLayer(hidden_dim)
            # If eval spatial size is known at construction, pre-initialize SSM like VSSM does
            if self.eval_spatial_size is not None:
                stride = self.feat_strides[idx]
                h = self.eval_spatial_size[1] // stride
                w = self.eval_spatial_size[0] // stride
                # initialize SSM on CPU here; model.to(...) will move it later
                try:
                    layer._init_ssm(device=None, dtype=None)
                except Exception:
                    # best-effort: ignore if init fails during construction
                    pass
            encoder_templates.append(layer)

        self.encoder = nn.ModuleList([
            TransformerEncoder(copy.deepcopy(encoder_templates[i]), num_encoder_layers)
            for i in range(len(self.use_encoder_idx))
        ])

        # top-down fpn
        self.lateral_convs = nn.ModuleList()
        self.fpn_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1, 0, -1):
            # TODO, add activation for those lateral convs
            if version == 'dfine':
                self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1))
            else:
                self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1, act=act))
            self.fpn_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2, round(expansion * hidden_dim // 2), round(3 * depth_mult), act=act) \
                if version == 'dfine' else CSPLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion, bottletype=VGGBlock)
            )
 
        # bottom-up pan
        self.downsample_convs = nn.ModuleList()
        self.pan_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1):
            self.downsample_convs.append(
                nn.Sequential(SCDown(hidden_dim, hidden_dim, 3, 2, act=act)) \
                if version == 'dfine' else ConvNormLayer_fuse(hidden_dim, hidden_dim, 3, 2, act=act)
            )
            self.pan_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2, round(expansion * hidden_dim // 2), round(3 * depth_mult), act=act) \
                if version == 'dfine' else CSPLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion, bottletype=VGGBlock)
            )

        self._reset_parameters()

    def _reset_parameters(self):
        """
        为需要的 encoder 索引生成并缓存 2D sin-cos 位置编码（当指定了 `eval_spatial_size` 时）。
        这些位置编码会以属性形式保存为 `pos_embed{idx}` 以便重复使用，避免每次 forward 重建。
        """
        if self.eval_spatial_size:
            for idx in self.use_encoder_idx:
                stride = self.feat_strides[idx]
                pos_embed = self.build_2d_sincos_position_embedding(
                    self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
                    self.hidden_dim, self.pe_temperature)
                setattr(self, f'pos_embed{idx}', pos_embed)
                # self.register_buffer(f'pos_embed{idx}', pos_embed)

    @staticmethod
    def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
        """
        生成 2D sin-cos 位置编码（DETR 风格）。

        Args:
            w (int): x 方向格点数（宽）
            h (int): y 方向格点数（高）
            embed_dim (int): 嵌入维度（必须能被 4 整除）
            temperature (float): 频率基数

        Returns:
            Tensor: 位置编码张量，形状 [1, w*h, embed_dim]
        """
        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h = torch.arange(int(h), dtype=torch.float32)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
        assert embed_dim % 4 == 0, \
            'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1. / (temperature ** omega)

        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]

        return torch.cat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

    def forward(self, feats):
        """
        前向流程：
        1. 将输入多尺度特征通过逐层投影转换为统一隐藏维度；
        2. 在 `use_encoder_idx` 指定的尺度上执行 Transformer 编码器以增强上下文；
        3. 通过自顶向下 FPN 融合，随后通过自底向上 PAN 进一步融合并生成输出特征列表；

        Args:
            feats (list[Tensor]): backbone 输出的多尺度特征，顺序与 `in_channels` 一致

        Returns:
            list[Tensor]: 融合后的多尺度特征
        """
        assert len(feats) == len(self.in_channels)
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        # encoder
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]
                # flatten [B, C, H, W] to [B, HxW, C]
                src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
                if self.training or self.eval_spatial_size is None:
                    pos_embed = self.build_2d_sincos_position_embedding(
                        w, h, self.hidden_dim, self.pe_temperature).to(src_flatten.device)
                else:
                    pos_embed = getattr(self, f'pos_embed{enc_ind}', None).to(src_flatten.device)
# 在已知空间尺寸 h,w 时，预先为 encoder 中的每个 layer 初始化 SSM，
# 以确保参数在 model.to(device) 后就位，且 optimizer 能正确包含这些参数。
                device = proj_feats[enc_ind].device
                dtype = proj_feats[enc_ind].dtype
                for layer in self.encoder[i].layers:
                            # 仅对我们自定义的 SS2DEncoderLayer 执行延迟初始化
                    if isinstance(layer, SS2DEncoderLayer) and getattr(layer, 'ssm', None) is None:
                                layer._init_ssm(device=device, dtype=dtype)
                memory :torch.Tensor = self.encoder[i](src_flatten, pos_embed=pos_embed)
                proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()

        # broadcasting and fusion
        inner_outs = [proj_feats[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_heigh = inner_outs[0]
            feat_low = proj_feats[idx - 1]
            feat_heigh = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_heigh)
            inner_outs[0] = feat_heigh
            upsample_feat = F.interpolate(feat_heigh, scale_factor=2., mode='nearest')
            inner_out = self.fpn_blocks[len(self.in_channels)-1-idx](torch.cat([upsample_feat, feat_low], dim=1))
            inner_outs.insert(0, inner_out)

        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_height = inner_outs[idx + 1]
            downsample_feat = self.downsample_convs[idx](feat_low)
            out = self.pan_blocks[idx](torch.cat([downsample_feat, feat_height], dim=1))
            outs.append(out)

        return outs
        '''