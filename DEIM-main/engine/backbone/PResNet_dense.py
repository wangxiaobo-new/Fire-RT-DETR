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
from .DMA import InPlaceSetSlice, apply_inplace_set
#from .history_fusion import HistoryDrivenFeatureAggregation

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
        '.block_queries',
        '.dw_conv.',
        '.pw_conv.',
        '.key_norm.',
        '.fusion.',
    )
    return any(marker in key for marker in dense_markers)


def _remap_dense_keys(state_dict: dict, model_state: dict) -> dict:
    """将 PResNet/BottleNeck 权重键名映射为 PResNet_dense 结构。

    仅对 DenseBlocks stage（model 中有 block0 属性）做 remap；
    非 DenseBlocks stage 保持原 key 不变。
    """
    import re
    remapped = {}
    for key, value in state_dict.items():
        match = re.match(r'(res_layers\.\d+)\.blocks\.(\d+)\.(.*)', key)
        if match:
            prefix = match.group(1)
            idx = int(match.group(2))
            rest = match.group(3)
            if idx == 0:
                candidate = f'{prefix}.block0.{rest}'
            else:
                candidate = f'{prefix}.blocks.{idx - 1}.{rest}'
            # 只有当 candidate key 在 model 中实际存在时才使用 remap，
            # 否则保持原 key（说明该 stage 不是 DenseBlocks）
            remapped[key] = candidate if candidate in model_state else key
        else:
            remapped[key] = key
    return remapped


def _load_matching_state_dict(model, state_dict, load_mode='all_matched', log_prefix='Backbone', verbose=True):
    model_state = model.state_dict()

    # ① 键名重映射：PResNet blocks.0 → DenseBlocks block0 (仅对 DenseBlocks stage)
    key_map = _remap_dense_keys(state_dict, model_state)
    remapped_state = {key_map[k]: v for k, v in state_dict.items()}
    loadable_state = {}
    skipped_mode = []
    skipped_missing = []
    skipped_shape = []

    for key, value in remapped_state.items():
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


class RMSNorm2d(nn.Module):
    """对 4D 特征图沿通道维 (dim=1) 做 RMS 归一化。

    区别于 BlockAttnRes.RMSNorm（沿最后一维归一化，仅适用于展平序列 (B, HW, C)），
    本类直接在 (B, C, H, W) 上沿通道维计算 RMS，保留 2D 空间结构。
    """
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)，沿 dim=1（通道维）计算 RMS
        rms = torch.sqrt(x.pow(2).mean(dim=1, keepdim=True) + self.eps)
        return self.weight * x / rms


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

class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6

class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)

class CoordAtt(nn.Module):
    def __init__(self, inp, oup, reduction=32):
        super(CoordAtt, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, inp // reduction)
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.norm = nn.BatchNorm2d(mip)
        self.norm._keep_bn_trainable = True  # 标记：_freeze_norm 遍历时跳过此 BN，保持可训练
        self.act = h_swish()
        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.norm(y)
        y = self.act(y)
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()
        out = identity +  (identity * a_w * a_h)
        return out
class BottleNeckwithCoordAtt(nn.Module):
    expansion = 4

    def __init__(self, ch_in, ch_out, stride, shortcut, act='relu', variant='b', use_coordatt=True):
        super().__init__()

        if variant == 'a':
            stride1, stride2 = stride, 1
        else:
            stride1, stride2 = 1, stride

        width = ch_out
        self.branch2a = ConvNormLayer(ch_in, width, 1, stride1, act=act)
        self.branch2b = ConvNormLayer(width, width, 3, stride2, act=act)#此后也是一个插入位置
        self.coord_att = CoordAtt(width, width) if use_coordatt else nn.Identity()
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
        out = self.coord_att(out)
        out = self.branch2c(out)
        short = x if self.shortcut else self.short(x)
        out = out + short
        out = self.act(out)
        return out


class FixedQueryHistoryFusion(nn.Module):
    """固定伪查询 + 深度可分离空间特征的历史融合器。

    Branch A (通道打分): 固定伪查询 q = w_i (nn.Parameter) 与 RMSNorm2d 归一化后的
        候选特征做 einsum('d,bdhw->bhw')，产生空间响应图。每个候选独立打分，
        不做两两比较——所有候选排队交给同一个固定评委看。

    Branch B (空间打分): 深度可分离卷积 (3x3 depthwise + 1x1 pointwise) 提取邻域
        局部结构（边缘、纹理、遮挡残片等），输出单通道空间响应图。

    两路相加除以温度 tau 后，沿候选维做 per-position softmax 得到注意力权重，
    加权融合得到 fused_mem (B, C_m, H, W)。
    """

    def __init__(self, mem_channels: int, num_blocks: int, tau: float = 1.0):
        super().__init__()
        # 每层一个固定评委，零初始化 → 训练初期 softmax 接近均匀分布
        self.block_queries = nn.Parameter(torch.zeros(num_blocks, mem_channels))
        self.key_norm = RMSNorm2d(mem_channels)
        
        '''     # Branch B: 深度可分离卷积，保留 H×W 空间结构
        self.dw_conv = nn.Conv2d(
            mem_channels, mem_channels, kernel_size=3,
            padding=1, groups=mem_channels, bias=False,
        ) '''
        #self.pw_conv = nn.Conv2d(mem_channels, 1, kernel_size=1, bias=False)
        self.tau = tau

    def forward(
        self,
        query_idx: int,
        current_mem: torch.Tensor,
        history_mem_list: list[torch.Tensor],
    ) -> torch.Tensor:
        """对候选集打分并加权融合。

        Args:
            query_idx: 当前 block 索引，用于选择 block_queries[query_idx]
            current_mem: 当前层的 memory 切片 (B, C_m, H, W)
            history_mem_list: DMA buffer 中的历史 memory 列表

        Returns:
            fused_mem: 加权融合后的 memory 特征 (B, C_m, H, W)
        """
        # 候选集 = [当前层, 历史0, 历史1, ...]  全维度参与，不降维
        candidates = [current_mem] + history_mem_list  # 每个 (B, C_m, H, W)
        T = len(candidates)
        query = self.block_queries[query_idx]  # (C_m,)
        normed_feats = [self.key_norm(f) for f in candidates]

        # ---- Branch A: 固定伪查询 × RMSNorm2d 候选 → 空间响应图 ----
        scores_A: list[torch.Tensor] = []
        for normed in normed_feats:
            resp = torch.einsum('d,bdhw->bhw', query, normed)  # (B, H, W) 求和维度 d 被消除，等价于对每个空间位置做向量内积
            scores_A.append(resp)
        scores_A = torch.stack(scores_A, dim=0)  # (T, B, H, W)

        """# ---- Branch B: 深度可分离卷积 → 单通道空间响应图 ----
        scores_B: list[torch.Tensor] = []
        for normed in normed_feats:
            spatial = self.pw_conv(F.relu(self.dw_conv(normed))).squeeze(1)  # (B, H, W)
            scores_B.append(spatial)
        scores_B = torch.stack(scores_B, dim=0)  # (T, B, H, W) """

        # ---- Branch A: 决定候选选择 ----+ scores_B先单分支打分测试
        logits = (scores_A) / self.tau  # (T, B, H, W)
        logits_flat = logits.flatten(2)              # (T, B, HW)
        weights_flat = F.softmax(logits_flat, dim=0)  # (T, B, HW) softmax 沿候选维 T
        weights = weights_flat.view_as(logits)        # (T, B, H, W)
        
        # ---- 加权融合：每个空间位置有独立的 T 路注意力权重 ----
        fused = sum(
            w.unsqueeze(1) * f
            for w, f in zip(weights.unbind(0), normed_feats)
        )  # (B, C_m, H, W)
        return fused


class ConvHistoryFusion(nn.Module):
    """无 query 的纯卷积历史融合器。

    T 个候选沿通道拼接为 (B, C_m×T, H, W)，
    经通道注意力 + 深度可分离空间增强，点卷积降维到 (B, C_m, H, W)。

    卷积核按实际通道数 C_used = C_m×T 动态裁剪（F.conv2d + weight slicing），
    不补零、不浪费计算、不引入噪声。
    """

    def __init__(self, mem_channels: int, num_blocks: int, tau: float = 1.0):
        super().__init__()
        C_m = mem_channels
        C_max = C_m * num_blocks  # 最大通道数 = stage 内 block 总数

        # Path B: 标准深度可分离卷积 (groups=C_max → 每通道独立3×3核)
        self.dw_conv = nn.Conv2d(C_max, C_max, kernel_size=3,
                                  padding=1, groups=C_max, bias=False)
        # Pointwise 降维: C_max → C_m
        self.out_conv = nn.Conv2d(C_max, C_m, kernel_size=1, bias=False)

        # Path A: 可学习通道注意力
        self.attn_scale = nn.Parameter(torch.ones(C_max, 1, 1))
        self.attn_bias  = nn.Parameter(torch.zeros(C_max, 1, 1))

        self.tau = tau

    def forward(self, query_idx: int, current_mem: torch.Tensor,
                history_mem_list: list[torch.Tensor]) -> torch.Tensor:
        B, C_m, H, W = current_mem.shape
        C_max = self.dw_conv.in_channels

        # ① T 个候选沿通道拼接 → (B, C_used, H, W)
        feats = torch.cat([current_mem] + history_mem_list, dim=1)
        C_used = feats.shape[1]

        # ② Path A: 全局通道注意力 (动态裁剪)
        gap = F.adaptive_avg_pool2d(feats, 1)                     # (B, C_used, 1, 1)
        gap = gap * self.attn_scale[:C_used] + self.attn_bias[:C_used]
        attn = torch.sigmoid(gap)

        # ③ Path B: 深度可分离空间增强
        if C_used == C_max:
            enhanced = self.dw_conv(feats)                         # 满容量: nn.Conv2d 直接调用
        else:
            dw_w = self.dw_conv.weight[:C_used]                    # (C_used, 1, 3, 3)
            enhanced = F.conv2d(feats, dw_w, padding=1, groups=C_used)
        enhanced = F.relu(enhanced)

        # ④ 门控 + 降维
        gated = attn * enhanced                                    # (B, C_used, H, W)
        if C_used == C_max:
            fused = self.out_conv(gated)                           # 满容量: nn.Conv2d 直接调用
        else:
            out_w = self.out_conv.weight[:, :C_used]               # (C_m, C_used, 1, 1)
            fused = F.conv2d(gated, out_w)

        return fused

class spatial_attention(nn.Module):
    def __init__(self, kernel_size=7):
        super(spatial_attention, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x0 = x  # [B,C,H,W]
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return x0 * self.sigmoid(x)
class Conv_Channel_HistoryFusion(nn.Module):
    """无 query 的纯卷积历史融合器。

    T 个候选沿通道拼接为 (B, C_m×T, H, W)，
    经通道注意力 + 深度可分离空间增强，点卷积降维到 (B, C_m, H, W)。

    卷积核按实际通道数 C_used = C_m×T 动态裁剪（F.conv2d + weight slicing），
    不补零、不浪费计算、不引入噪声。
    """

    def __init__(self, mem_channels: int, num_blocks: int):
        super().__init__()
        C_m = mem_channels
        C_max = C_m * num_blocks  # 最大通道数 = stage 内 block 总数

        # Path B: 标准深度可分离卷积 (groups=C_max → 每通道独立3×3核)
        self.dw_conv = nn.Conv2d(C_max, C_max, kernel_size=3,
                                  padding=1, groups=C_max, bias=False)
        # Pointwise 降维: C_max → C_m
        self.out_conv = nn.Conv2d(C_max, C_m, kernel_size=1, bias=False)

        # Path A: 可学习通道注意力
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(C_max, C_max // 8, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(C_max // 8, C_max, 1, bias=False)
        self.sigmoid = nn.Sigmoid()
        self.spa = spatial_attention
    def forward(self, query_idx: int, current_mem: torch.Tensor,
                history_mem_list: list[torch.Tensor]) -> torch.Tensor:
        B, C_m, H, W = current_mem.shape
        #C_max = self.dw_conv.in_channels

        # ① T 个候选沿通道拼接 → (B, C_used, H, W)
        feats = torch.cat([current_mem] + history_mem_list, dim=1)
        C_used = feats.shape[1]

        # ② Path A: 全局通道注意力 (动态裁剪)
        """ if C_used == C_max:
            avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(feats))))
            max_out = self.fc2(self.relu1(self.fc1(self.max_pool(feats)))) """
        
        # fc1 裁剪输入通道: (C_max//8, C_max, 1, 1) → (C_max//8, C_used, 1, 1)
        fc1_w = self.fc1.weight[:, :C_used]
        avg_mid = F.relu(F.conv2d(self.avg_pool(feats), fc1_w))
        max_mid = F.relu(F.conv2d(self.max_pool(feats), fc1_w))
        # fc2 裁剪输出通道: (C_max, C_max//8, 1, 1) → (C_used, C_max//8, 1, 1)
        fc2_w = self.fc2.weight[:C_used]
        avg_out = F.conv2d(avg_mid, fc2_w)
        max_out = F.conv2d(max_mid, fc2_w)
        
        out = avg_out + max_out
        attn = self.sigmoid(out)
        gated = attn * feats
        # ③ Path B: 深度可分离空间增强
        """ if C_used == C_max:
            enhanced = self.dw_conv(feats)                         # 满容量: nn.Conv2d 直接调用
        else:
            dw_w = self.dw_conv.weight[:C_used]                    # (C_used, 1, 3, 3)
            enhanced = F.conv2d(feats, dw_w, padding=1, groups=C_used)
        enhanced = F.relu(enhanced) """

        # ④ 门控 + 降维
        #gated = attn * enhanced       
        # enhanced = F.relu(enhanced)   
        #                           # (B, C_used, H, W)

        out_w = self.out_conv.weight[:, :C_used]               # (C_m, C_used, 1, 1)
        fused = F.conv2d(gated, out_w)

        return fused
class Conv_Channel_HistoryFusion1(nn.Module):
    """无 query 的纯卷积历史融合器。

    T 个候选沿通道拼接为 (B, C_m×T, H, W)，
    经通道注意力 + 深度可分离空间增强，点卷积降维到 (B, C_m, H, W)。

    卷积核按实际通道数 C_used = C_m×T 动态裁剪（F.conv2d + weight slicing），
    不补零、不浪费计算、不引入噪声。
    """

    def __init__(self, mem_channels: int, num_blocks: int):
        super().__init__()
        C_m = mem_channels
        C_max = C_m * num_blocks # 最大通道数 = stage 内 block 总数

        # Path B: 标准深度可分离卷积 (groups=C_max → 每通道独立3×3核)
        #self.dw_conv = nn.Conv2d(C_max, C_max, kernel_size=3,padding=1, groups=C_max, bias=False)
        # Pointwise 降维: C_max → C_m
        self.out_conv = nn.Conv2d(C_max, C_m, kernel_size=1, bias=False)

        # Path A: 可学习通道注意力
        self.attn_scale = nn.Parameter(torch.ones(C_max, 1, 1))
        self.attn_bias  = nn.Parameter(torch.zeros(C_max, 1, 1))

        self.spa = spatial_attention
    def forward(self, query_idx: int, current_mem: torch.Tensor,history_mem_list: list[torch.Tensor]) -> torch.Tensor:
        B, C_m, H, W = current_mem.shape
        #C_max = self.dw_conv.in_channels

        # ① T 个候选沿通道拼接 → (B, C_used, H, W)
        feats = torch.cat([current_mem] + history_mem_list, dim=1)
        # ② Path A: 全局通道注意力 (动态裁剪)
        gap = F.adaptive_avg_pool2d(feats, 1)                       # (B, C_max, 1, 1)
        gap = gap * self.attn_scale+self.attn_bias
        attn = torch.sigmoid(gap)                                     # (B, C_max, 1, 1)
        gated = attn * feats                                          # (B, C_max, H, W)
        # ③ Path B: 深度可分离空间增强
        """ if C_used == C_max:
            enhanced = self.dw_conv(feats)                         # 满容量: nn.Conv2d 直接调用
        else:
            dw_w = self.dw_conv.weight[:C_used]                    # (C_used, 1, 3, 3)
            enhanced = F.conv2d(feats, dw_w, padding=1, groups=C_used)
        enhanced = F.relu(enhanced) """

        # ④ 门控 + 降维
        #gated = attn * enhanced       
        # enhanced = F.relu(enhanced)   
        fused = self.out_conv(gated)
        return fused
class Conv_Channel_HistoryFusion1(nn.Module):
    """无 query 的纯卷积历史融合器。

    T 个候选沿通道拼接为 (B, C_m×T, H, W)，
    经通道注意力 + 深度可分离空间增强，点卷积降维到 (B, C_m, H, W)。

    卷积核按实际通道数 C_used = C_m×T 动态裁剪（F.conv2d + weight slicing），
    不补零、不浪费计算、不引入噪声。
    """

    def __init__(self, mem_channels: int, num_blocks: int):
        super().__init__()
        C_m = mem_channels
        C_max = C_m * num_blocks # 最大通道数 = stage 内 block 总数

        # Path B: 标准深度可分离卷积 (groups=C_max → 每通道独立3×3核)
        #self.dw_conv = nn.Conv2d(C_max, C_max, kernel_size=3,padding=1, groups=C_max, bias=False)
        # Pointwise 降维: C_max → C_m
        self.out_conv = nn.Conv2d(C_max, C_m, kernel_size=1, bias=False)

        # Path A: 可学习通道注意力
        self.attn_scale = nn.Parameter(torch.ones(C_max, 1, 1))
        self.attn_bias  = nn.Parameter(torch.zeros(C_max, 1, 1))

        self.spa = spatial_attention
    def forward(self, query_idx: int, current_mem: torch.Tensor,history_mem_list: list[torch.Tensor]) -> torch.Tensor:
        B, C_m, H, W = current_mem.shape
        #C_max = self.dw_conv.in_channels

        # ① T 个候选沿通道拼接 → (B, C_used, H, W)
        feats = torch.cat([current_mem] + history_mem_list, dim=1)
        # ② Path A: 全局通道注意力 (动态裁剪)
        gap = F.adaptive_avg_pool2d(feats, 1)                       # (B, C_max, 1, 1)
        max = F.adaptive_max_pool2d(feats, 1)                       # (B, C_max, 1, 1)
        gap = gap * self.attn_scale+self.attn_bias
        attn = torch.sigmoid(gap)                                     # (B, C_max, 1, 1)
        gated = attn * feats                                          # (B, C_max, H, W)
        # ③ Path B: 深度可分离空间增强
        """ if C_used == C_max:
            enhanced = self.dw_conv(feats)                         # 满容量: nn.Conv2d 直接调用
        else:
            dw_w = self.dw_conv.weight[:C_used]                    # (C_used, 1, 3, 3)
            enhanced = F.conv2d(feats, dw_w, padding=1, groups=C_used)
        enhanced = F.relu(enhanced) """

        # ④ 门控 + 降维
        #gated = attn * enhanced       
        # enhanced = F.relu(enhanced)   
        fused = self.out_conv(gated)
        return fused
class Conv_Channel_HistoryFusion2(nn.Module):
    """无 query 的纯卷积历史融合器。
    T 个候选沿通道拼接为 (B, C_m×T, H, W)，
    经通道注意力 + 深度可分离空间增强，点卷积降维到 (B, C_m, H, W)。

    卷积核按实际通道数 C_used = C_m×T 动态裁剪（F.conv2d + weight slicing），
    不补零、不浪费计算、不引入噪声。
    """

    def __init__(self, mem_channels: int, num_blocks: int):
        super().__init__()
        C_m = mem_channels
        C_max = C_m * num_blocks # 最大通道数 = stage 内 block 总数
# ✅ 通道注意力（SE-Net 风格）
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(C_max, max(16, C_max // 8))  # 降维
        self.fc2 = nn.Linear(max(16, C_max // 8), C_max)  # 升维
        self.relu1 = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
        self.norm_gap = nn.LayerNorm(C_max)
        #self.norm_gap._keep_bn_trainable = True  # 标记：_freeze_norm 遍历时跳过此 BN，保持可训练
        """ # ✅ 空间增强（恢复）
        self.dw_conv = nn.Conv2d(C_max, C_max, 3, padding=1, 
                                 groups=C_max, bias=False)
        self.relu2 = nn.ReLU(inplace=True) 
        """
        
# ✅ 降维
        self.out_conv = nn.Conv2d(C_max, C_m, 1, bias=False)
        self.relu2 = nn.ReLU(inplace=True)
    def forward(self, query_idx, current_mem, history_mem_list):
        B, C_m, H, W = current_mem.shape
        # 拼接
        feats = torch.cat( [current_mem] + history_mem_list, dim=1)
        C_used = feats.shape[1]
        
        # ✅ 路径 A：通道注意力
        gap = self.gap(feats).view(B, C_used)  # (B, C_used, 1, 1)
        gap = self.norm_gap(gap)
        #gap = F.softmax(gap, dim=1)
        gap = self.relu1(self.fc1(gap))  # ← 加入非线性
        gap = self.fc2(gap)
        gap = self.sigmoid(gap).view(B, C_used, 1, 1)
        
        """         # ✅ 路径 B：空间增强
        dw_w = self.dw_conv.weight[:C_used]
        spatial = F.conv2d(feats, dw_w, padding=1, groups=C_used)
        spatial = self.relu2(spatial)
"""
        
        # ✅ 融合：注意力门控 + 空间增强
        fused = gap*feats+feats  # 残差连接
        
        # ✅ 降维 + 激活
        fused = self.out_conv(fused)
        fused = self.relu2(fused)
        
        return fused
class AttnResHistoryFusion(nn.Module):
    """Depth-attention history fusion (AttnRes-inspired, CNN feature-map variant).

    Replaces static channel-SE mixing with input-dependent softmax attention
    over depth candidates [current_mem, mem_0, ..., mem_{i-1}]:

        v_t = memory slice t                         (B, C_m, H, W)
        k_t = RMSNorm_C(v_t)                         (parameter-free)
        logit_t(p) = <q, k_t(p)> / sqrt(C_m)         (q: learned per-block query)
        alpha(p) = softmax_t(logit_t(p))             (per-pixel, input-dependent)
        mix = sum_t alpha_t(p) * v_t(p)
        out = current_mem + proj_1x1(mix)            (proj zero-initialised)

    With the zero-initialised projection, ``out == current_mem`` at init, so
    DHF with ``dense_memory_mode='replace'`` is an exact identity drop-in over
    the baseline bottleneck (no extra-channel capacity confound).
    Inspired by Attention Residuals / Block AttnRes (MoonshotAI, 2026) and
    DenseFormer depth-weighted aggregation, adapted to a few CNN memory slices.
    """

    def __init__(self, mem_channels: int, num_blocks: int, variant: str = 'v1'):
        super().__init__()
        self.mem_channels = int(mem_channels)
        self.num_blocks = int(num_blocks)
        self.variant = str(variant)
        self.eps = 1e-6
        self.last_alpha = None
        if self.variant == 'center_mean':
            # v3 control: uniform weights over centered candidates; only scalar gate is learned.
            self.query = None
            self.out_proj = None
            self.scale = 1.0
            self.gate_logit = nn.Parameter(torch.logit(torch.tensor(0.05)))
        else:
            # Per-block learned pseudo-query (AttnRes w_l), shared over spatial positions.
            if self.variant in ('center', 'delta'):
                # Small non-zero init breaks softmax symmetry; gate keeps output near identity.
                self.query = nn.Parameter(torch.randn(self.mem_channels) * 0.02)
            else:
                self.query = nn.Parameter(torch.zeros(self.mem_channels))
            if self.variant in ('v2', 'center', 'delta'):
                # v2/v3: convex mix + learnable scalar gate (no extra 1x1 projection);
                # no 1/sqrt(C_m) logit shrink; gate initialised small (near identity).
                self.out_proj = None
                self.scale = 1.0
                self.gate_logit = nn.Parameter(torch.logit(torch.tensor(0.05)))
            else:
                # v1 legacy: zero-init residual projection (exact identity at init).
                self.out_proj = nn.Conv2d(self.mem_channels, self.mem_channels, kernel_size=1, bias=False)
                nn.init.zeros_(self.out_proj.weight)
                self.scale = self.mem_channels ** -0.5
                self.gate_logit = None

    def forward(self, query_idx, current_mem, history_mem_list):
        tokens = [current_mem] + list(history_mem_list)
        # (B, T, C_m, H, W)
        v = torch.stack(tokens, dim=1)
        if self.variant == 'delta':
            # Delta candidates: consecutive differences in chronological order
            # [mem_0, ..., mem_{i-1}, current] -> [d_0=mem_0, d_k=seq_k-seq_{k-1}].
            if v.shape[1] > 1:
                seq = torch.cat([v[:, 1:], v[:, 0:1]], dim=1)
                deltas = torch.cat([seq[:, 0:1], seq[:, 1:] - seq[:, :-1]], dim=1)
            else:
                deltas = v
            d_f = deltas.float()
            d_norm = d_f * torch.rsqrt(d_f.pow(2).mean(dim=2, keepdim=True) + self.eps)
            logits = (d_norm * self.query.float().view(1, 1, -1, 1, 1)).sum(dim=2) * self.scale
            alpha = torch.softmax(logits, dim=1).to(v.dtype)
            if not self.training:
                self.last_alpha = alpha.detach()
            mix_d = (alpha.unsqueeze(2) * deltas).sum(dim=1)
            gate = torch.sigmoid(self.gate_logit)
            return current_mem + gate * mix_d
        if self.variant in ('center', 'center_mean'):
            # Centered candidates relative to current memory: current token is exactly zero,
            # so softmax includes a "no update" option; differences make gate/query gradients
            # non-degenerate even when raw candidates are highly correlated (D2 fix).
            cur = v[:, 0:1]
            d = v - cur
            T = v.shape[1]
            if self.variant == 'center':
                d_f = d.float()
                d_norm = d_f * torch.rsqrt(d_f.pow(2).mean(dim=2, keepdim=True) + self.eps)
                logits = (d_norm * self.query.float().view(1, 1, -1, 1, 1)).sum(dim=2) * self.scale
                alpha = torch.softmax(logits, dim=1).to(v.dtype)
            else:
                alpha = torch.full((v.shape[0], T, v.shape[3], v.shape[4]),
                                   1.0 / T, device=v.device, dtype=v.dtype)
            if not self.training:
                self.last_alpha = alpha.detach()
            mix_d = (alpha.unsqueeze(2) * d).sum(dim=1)
            gate = torch.sigmoid(self.gate_logit)
            return current_mem + gate * mix_d
        # Per-position RMSNorm over channels; fp32 for stable softmax under AMP.
        v_f = v.float()
        v_norm = v_f * torch.rsqrt(v_f.pow(2).mean(dim=2, keepdim=True) + self.eps)
        logits = (v_norm * self.query.float().view(1, 1, -1, 1, 1)).sum(dim=2) * self.scale
        alpha = torch.softmax(logits, dim=1).to(v.dtype)
        if not self.training:
            # Diagnostics only (P0 audit): expose depth-attention weights without changing outputs.
            self.last_alpha = alpha.detach()
        mix = (alpha.unsqueeze(2) * v).sum(dim=1)  # (B, C_m, H, W)
        if self.variant == 'v2':
            gate = torch.sigmoid(self.gate_logit)
            return current_mem + gate * (mix - current_mem)
        return current_mem + self.out_proj(mix)


class Conv_Channel_HistoryFusion3(nn.Module):
    """无 query 的纯卷积历史融合器。
    T 个候选沿通道拼接为 (B, C_m×T, H, W)，
    经通道注意力 + 深度可分离空间增强，点卷积降维到 (B, C_m, H, W)。

    卷积核按实际通道数 C_used = C_m×T 动态裁剪（F.conv2d + weight slicing），
    不补零、不浪费计算、不引入噪声。
    """

    def __init__(self, mem_channels: int, num_blocks: int):
        super().__init__()
        C_m = mem_channels
        C_max = C_m * num_blocks # 最大通道数 = stage 内 block 总数
# ✅ 通道注意力（SE-Net 风格）
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(C_max, max(16, C_max // 8))  # 降维
        self.fc2 = nn.Linear(max(16, C_max // 8), C_max)  # 升维
        self.relu1 = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
        self.norm_gap = nn.LayerNorm(C_max)
        #self.norm_gap._keep_bn_trainable = True  # 标记：_freeze_norm 遍历时跳过此 BN，保持可训练
 # ✅ 空间增强（恢复）
        self.dw_conv = nn.Conv2d(C_max, C_max, 3, padding=1, 
                                 groups=C_max, bias=False)
        self.relu3 = nn.ReLU(inplace=True) 
        
        
# ✅ 降维
        self.out_conv = nn.Conv2d(C_max, C_m, 1, bias=False)
        self.relu2 = nn.ReLU(inplace=True)
    def forward(self, query_idx, current_mem, history_mem_list):
        B, C_m, H, W = current_mem.shape
        # 拼接
        feats = torch.cat( [current_mem] + history_mem_list, dim=1)
        C_used = feats.shape[1]
        
        # ✅ 路径 A：通道注意力
        gap = self.gap(feats).view(B, C_used)  # (B, C_used, 1, 1)
        gap = self.norm_gap(gap)
        gap = self.relu1(self.fc1(gap))  # ← 加入非线性
        gap = self.fc2(gap)
        gap = self.sigmoid(gap).view(B, C_used, 1, 1)
        # ✅ 路径 B：空间增强
        dw_w = self.dw_conv.weight[:C_used]
        spatial = F.conv2d(feats, dw_w, padding=1, groups=C_used)
        spatial = self.relu3(spatial)

        
        # ✅ 融合：注意力门控 + 空间增强
        fused = gap*feats+spatial*feats+feats  # 残差连接
        
        # ✅ 降维 + 激活
        fused = self.out_conv(fused)
        fused = self.relu2(fused)
        
        return fused
class Soft_HistoryFusion(nn.Module):
    """无 query 的纯卷积历史融合器。
    T 个候选沿通道拼接为 (B, C_m×T, H, W)，
    经通道注意力 + 深度可分离空间增强，点卷积降维到 (B, C_m, H, W)。

    卷积核按实际通道数 C_used = C_m×T 动态裁剪（F.conv2d + weight slicing），
    不补零、不浪费计算、不引入噪声。
    """

    def __init__(self, mem_channels: int, num_blocks: int):
        super().__init__()
        C_m = mem_channels
        C_max = C_m * num_blocks # 最大通道数 = stage 内 block 总数
# ✅ 通道注意力（SE-Net 风格）
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(C_max, max(16, C_max // 8))  # 降维
        self.fc2 = nn.Linear(max(16, C_max // 8), C_max)  # 升维
        self.gelu = nn.GELU()
        self.sigmoid = nn.Sigmoid()
        self.norm_gap = nn.LayerNorm(C_max)
        #self.norm_gap._keep_bn_trainable = True  # 标记：_freeze_norm 遍历时跳过此 BN，保持可训练
        """ # ✅ 空间增强（恢复）
        self.dw_conv = nn.Conv2d(C_max, C_max, 3, padding=1, 
                                 groups=C_max, bias=False)
        self.relu2 = nn.ReLU(inplace=True) 
        """
        
# ✅ 降维
        self.out_conv = nn.Conv2d(C_max, C_m, 1, bias=False)
        self.leakyrelu = nn.LeakyReLU(inplace=True)
    def forward(self, query_idx, current_mem, history_mem_list):
        B, C_m, H, W = current_mem.shape
        # 拼接
        feats = torch.cat( [current_mem] + history_mem_list, dim=1)
        C_used = feats.shape[1]
        
        # ✅ 路径 A：通道注意力
        gap = self.gap(feats).view(B, C_used)  # (B, C_used, 1, 1)
        gap = self.norm_gap(gap)
        #gap = F.softmax(gap, dim=1)
        gap = self.gelu(self.fc1(gap))  # ← 加入非线性
        gap = self.fc2(gap)
        gap = self.sigmoid(gap).view(B, C_used, 1, 1)
        
        """         # ✅ 路径 B：空间增强
        dw_w = self.dw_conv.weight[:C_used]
        spatial = F.conv2d(feats, dw_w, padding=1, groups=C_used)
        spatial = self.relu2(spatial)
"""
        
        # ✅ 融合：注意力门控 + 空间增强
        fused = gap*feats+feats  # 残差连接
        
        # ✅ 降维 + 激活
        fused = self.out_conv(fused)
        fused = self.leakyrelu(fused)
        
        return fused
    
class DenseMemoryAllocator(nn.Module):
    """
    在 partial_group_memory 模式下固定选出 memory 通道切片。

    当前语义里主干块处理全通道，memory 分支只负责：
    1. 从 block 输入里读取旧切片作为 history query；
    2. 保留 block 输出的全通道主干结果，再额外拼接 bypass memory 支路。
    """

    def __init__(self, channels, memory_ratio=0.25, memory_groups=4):
        super().__init__()
        self.channels = int(channels)
        self.memory_ratio = float(memory_ratio)
        self.memory_groups = max(1, int(memory_groups))


        requested_channels = int(round(self.channels * self.memory_ratio))
        requested_channels = max(self.memory_groups, requested_channels)
        max_memory_channels = self.channels - 1
        aligned_memory_channels = min(requested_channels, max_memory_channels)
        aligned_memory_channels = (aligned_memory_channels // self.memory_groups) * self.memory_groups
        if aligned_memory_channels <= 0:
            aligned_memory_channels = self.memory_groups
        if aligned_memory_channels >= self.channels:
            aligned_memory_channels = self.channels - (self.channels % self.memory_groups or self.memory_groups)
        if aligned_memory_channels <= 0 or aligned_memory_channels >= self.channels:
            raise ValueError(
                f'无法为 channels={channels} 构造合法 memory split，'
                f'ratio={memory_ratio}, groups={memory_groups}'
            )

        self.memory_channels = int(aligned_memory_channels)
        self.keep_channels = int(self.channels - self.memory_channels)
        self.group_channels = int(self.memory_channels // self.memory_groups)

    def _check_input(self, x):
        if x.shape[1] != self.channels:
            raise ValueError(
                f'DenseMemoryAllocator 期望通道数 {self.channels}，收到 {x.shape[1]}'
            )

    def select_prefix(self, x):
#从输入特征 x 中切出前 keep_channels 个通道作为主干处理的部分，剩下的 memory_channels 个通道作为 memory 分支处理的部分。
        self._check_input(x)
        return x[:, :self.keep_channels]

    def select_memory(self, x):
        self._check_input(x)
        return x[:, self.keep_channels:]

    def split(self, x):
        keep = self.select_prefix(x)
        mem = self.select_memory(x)
        return keep, mem

    def split_groups(self, x):
        keep = self.select_prefix(x)
        mem = self.select_memory(x)
        batch_size, _, height, width = mem.shape
        groups = mem.contiguous().view(batch_size, self.memory_groups, self.group_channels, height, width)
        return keep, mem, groups

    def write_memory(self, x, mem):
        self._check_input(x)
        if mem.dim() == 5:
            batch_size, groups, group_channels, height, width = mem.shape
            mem = mem.contiguous().view(batch_size, groups * group_channels, height, width)
        if mem.shape[1] != self.memory_channels:
            raise ValueError(
                f'DenseMemoryAllocator mem 通道数不匹配，期望 {self.memory_channels}，收到 {mem.shape[1]}'
            )
        # 主干输出保持全通道不丢失，history memory 作为附加支路拼到通道维末尾。
        return torch.cat([x, mem], dim=1)

    def merge(self, keep, mem):
        # 兼容旧接口；新主路径改为 write_memory(full_x, mem)。
        if mem.dim() == 5:
            batch_size, groups, group_channels, height, width = mem.shape
            mem = mem.contiguous().view(batch_size, groups * group_channels, height, width)
        return torch.cat([keep, mem], dim=1)

def _build_dense_fusion_norm(norm_type, channels, groups_hint=4):
    """为 mem 分支构造归一化层，方便在 BN/GN/LN 间切换。"""
    norm_type = str(norm_type).lower()
    if norm_type == 'bn':
        return nn.BatchNorm2d(channels)
    if norm_type == 'ln':
        return nn.GroupNorm(1, channels)
    num_groups = min(int(groups_hint), int(channels))
    while num_groups > 1 and channels % num_groups != 0:
        num_groups -= 1
    return nn.GroupNorm(num_groups, channels)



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




class DenseMemoryBottleNeck(nn.Module):
    """带 memory 旁路拼接的 BottleNeck。

    在 branch2b(3x3) 之后切出 memory 通道（DenseMemoryAllocator.select_memory），
    与 DMA buffer 中的历史 memory 组成候选集，
    经 FixedQueryHistoryFusion 融合后与主路径 concat 送入 branch2c(1x1 expand)。

    branch2c 输入通道从 width 扩展为 width + C_m，
    memory 旁路是拼接而非加法，确保主路径全通道信息不丢失。
    """
    expansion = 4

    def __init__(
        self,
        ch_in: int,
        ch_out: int,
        stride: int,
        shortcut: bool,
        act: str,
        variant: str,
        memory_allocator: DenseMemoryAllocator,
        block_idx: int,
        fusion_module: FixedQueryHistoryFusion,
        use_coordatt: bool = True,
        memory_mode: str = 'concat',
    ):
        super().__init__()
        if variant == 'a':
            stride1, stride2 = stride, 1
        else:
            stride1, stride2 = 1, stride
        width = ch_out

        # 标准瓶颈前两件 —— 完全不变
        self.branch2a = ConvNormLayer(ch_in, width, 1, stride1, act=act)
        self.branch2b = ConvNormLayer(width, width, 3, stride2, act=act)
        #self.coord_att = CoordAtt(width, width)  # branch2b 之后、切分之后，仅作用于主路径
        self.memory_allocator = memory_allocator#负责在特征图中切出 memory 通道，
        C_m = memory_allocator.memory_channels
        self.block_idx = block_idx
        if memory_mode not in ('concat', 'replace'):
            raise ValueError(f"memory_mode must be 'concat' or 'replace', got {memory_mode}")
        self.memory_mode = memory_mode
        # concat: 额外拼接 C_m 通道（旧行为）；replace: 用融合后的 memory 替换原 mem 切片（不增加通道/参数）
        branch_in_channels = width if memory_mode == 'replace' else width + C_m
        self.coord_att = CoordAtt(branch_in_channels, branch_in_channels) if use_coordatt else nn.Identity()
        self.branch2c = ConvNormLayer(branch_in_channels, ch_out * self.expansion, 1, 1)
        # memory 旁路组件
        
        #拼接 memory 支路，以及管理 memory 分组等细节。
        #它的设计让主路径和 memory 支路在通道维上保持清晰分离，简化了后续的融合逻辑。
        
        self.fusion = fusion_module  # FixedQueryHistoryFusion
        
        # Block1+ 均为 shortcut=True, identity 短路
        self.shortcut_flag = shortcut
        if not shortcut:
            if variant == 'd' and stride == 2:
                self.short = nn.Sequential(OrderedDict([
                    ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                    ('conv', ConvNormLayer(ch_in, ch_out * self.expansion, 1, 1)),
                ]))
            else:
                self.short = ConvNormLayer(ch_in, ch_out * self.expansion, 1, stride)

        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(
        self,
        x: torch.Tensor,
        history_prefix: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """前向传播。

        Args:
            x: 输入特征 (B, C_in, H, W)
            history_prefix: DMA buffer 前缀视图 (i, B, C_m, H, W)，
                其中 i 是已写入的历史数量（不含本层）

        Returns:
            out: 输出特征 (B, expansion*ch_out, H, W)
        """
        out = self.branch2a(x)
        out = self.branch2b(out)  # (B, width, H, W) ← 记忆插入点

        # 切分: mem_i 保持 branch2b 原始特征，写入 DMA buffer 供后续 block 查询
        mem_i = self.memory_allocator.select_memory(out)  # (B, C_m, H, W)
        self.cached_branch2b_mem = mem_i

        # 历史融合: 先融合再拼接，fused_mem 取代原始 mem_i
        if history_prefix is not None and history_prefix.shape[0] > 0:
            history_mems = [
                history_prefix[j] for j in range(history_prefix.shape[0])
            ]
            fused_mem = self.fusion(self.block_idx, mem_i, history_mems)
        else:
            fused_mem = mem_i

        # 防御：FLOPs tracer 可能干扰 InPlaceSetSlice 导致 fused_mem 为 None，回退到 mem_i
        if fused_mem is None:
            fused_mem = mem_i

        # concat: 拼接 memory 旁路；replace: 用融合 memory 替换原最后一组 C_m 通道
        if self.memory_mode == 'replace':
            keep = out[:, :self.memory_allocator.keep_channels]
            out = torch.cat([keep, fused_mem], dim=1)  # (B, width, H, W)
        else:
            out = torch.cat([out, fused_mem], dim=1)  # (B, width+C_m, H, W)
        main_feat = self.coord_att(out)
        main_out = self.branch2c(main_feat)
          # (B, expansion*ch_out, H, W)此处的设计确保了主路径的全通道信息不受 memory 旁路的干扰，
          # memory 作为附加支路被拼接进来，提供额外的信息补充，但不会稀释主路径的特征表达。

        # 残差连接
        short = x if self.shortcut_flag else self.short(x)
        return self.act(main_out + short)


class Block0BottleNeck(BottleNeckwithCoordAtt):
    '''带 branch2b 缓存的 BottleNeck，用于 DenseBlocks 的 Block0。

    与 BottleNeckwithCoordAtt 完全等价（前向结果一致），额外将 branch2b 输出
    缓存到 self.cached_branch2b 中，供 DenseBlocks 提取 mem_0 写入 DMA buffer。
    '''

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.branch2a(x)
        out = self.branch2b(out)  # ← 记忆提取点
        self.cached_branch2b = out  # 缓存 branch2b 输出
        out = self.coord_att(out)
        out = self.branch2c(out)

        short = x if self.shortcut else self.short(x)
        out = out + short
        out = self.act(out)
        return out  
 
# class Block0BottleNeck(nn.Module):
#      expansion = 4

#      def __init__(self, ch_in, ch_out, stride, shortcut, act='relu', variant='b'):
#          super().__init__()

#          if variant == 'a':
#              stride1, stride2 = stride, 1
#          else:
#              stride1, stride2 = 1, stride

#          width = ch_out
#          self.branch2a = ConvNormLayer(ch_in, width, 1, stride1, act=act)
#          self.branch2b = ConvNormLayer(width, width, 3, stride2, act=act)#此后也是一个插入位置
#          self.branch2c = ConvNormLayer(width, ch_out * self.expansion, 1, 1)
        
#          self.shortcut = shortcut
#          if not shortcut:
#              if variant == 'd' and stride == 2:
#                  self.short = nn.Sequential(OrderedDict([
#                      ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
#                      ('conv', ConvNormLayer(ch_in, ch_out * self.expansion, 1, 1)),
#                  ]))
#              else:
#                  self.short = ConvNormLayer(ch_in, ch_out * self.expansion, 1, stride)

#          self.act = nn.Identity() if act is None else get_activation(act)

#      def forward(self, x):
#          out = self.branch2a(x)
#          out = self.branch2b(out)
#          self.cached_branch2b = out 
#          out = self.branch2c(out)
#          short = x if self.shortcut else self.short(x)
#          out = out + short
#          out = self.act(out)
#          return out 

class DenseBlocks(nn.Module):
    """整合 DMA + AttnRes 的 Dense Stage。

    块间信息流：
    - Block0: Block0BottleNeck，branch2b 输出切出 mem_0 → DMA buffer[0]
    - Block i>0: DenseMemoryBottleNeck，内部从 branch2b 切出 mem_i，
      与 DMA buffer 中历史 [mem_0..mem_{i-1}] 组成候选集，
      经 FixedQueryHistoryFusion 融合后 mem_i 写入 DMA buffer[i

    无 stage_input_adapter；Block0 的 shortcut=False 内部处理下采样对齐。
    """

    def __init__(
        self,
        ch_in: int,
        ch_out: int,
        count: int,#buffer 大小 = block 数量，Block0 不下采样，后续 Block1+ 不下采样，整个 stage 在 Block0 内完成下采样
        stage_num: int,
        act: str = 'relu',
        variant: str = 'b',
        memory_ratio: float = 0.25,
        memory_groups: int = 4,
        tau: float = 1.0,
        history_detach: bool = False,
        fusion_mode: str = 'fixed_query',
        use_coordatt: bool = True,
        memory_mode: str = 'concat',
    ):
        super().__init__()
        self.n_blocks = count
        self.use_coordatt = bool(use_coordatt)
        self.history_detach = history_detach

        # MemoryAllocator 作用于 branch2b 输出通道 width=ch_out
        self.memory_allocator = DenseMemoryAllocator(
            channels=ch_out,
            memory_ratio=memory_ratio,
            memory_groups=memory_groups,
        )

        # Block0: Block0BottleNeck（下采样在第一块完成，缓存 branch2b 输出）
        self.block0 = Block0BottleNeck(
            ch_in, ch_out,
            stride=2 if stage_num != 2 else 1,
            shortcut=False,
            variant=variant, act=act,
            use_coordatt=use_coordatt,
        )

        # Block1+: DenseMemoryBottleNeck (expansion=4, 始终使用 BottleNeck 语义)
        # conv 模式每 block 独立 fusion：Block i 候选数 = current + i 条历史 = i+1, C_max = C_m×(i+1) = C_used, 无需 weight slicing
        stage_out_channels = ch_out * 4
        self.blocks = nn.ModuleList()
        for i in range(1, count):
            if fusion_mode == 'conv':
                fusion = Conv_Channel_HistoryFusion2(
                    mem_channels=self.memory_allocator.memory_channels,
                    num_blocks=i + 1,
                )
            elif fusion_mode in ('attnres', 'attn_res', 'depth_attn', 'attnres_v2',
                                 'attnres_center', 'attnres_center_mean', 'attnres_delta'):
                _variant = {
                    'attnres_v2': 'v2',
                    'attnres_center': 'center',
                    'attnres_center_mean': 'center_mean',
                    'attnres_delta': 'delta',
                }.get(fusion_mode, 'v1')
                fusion = AttnResHistoryFusion(
                    mem_channels=self.memory_allocator.memory_channels,
                    num_blocks=i + 1,
                    variant=_variant,
                )
            else:
                # fixed_query 模式共享一个 fusion（内部通过 block_queries[query_idx] 区分）
                if i == 1:
                    self.fusion = FixedQueryHistoryFusion(
                        mem_channels=self.memory_allocator.memory_channels,
                        num_blocks=count,
                        tau=tau,
                    )
                fusion = self.fusion
            self.blocks.append(
                DenseMemoryBottleNeck(
                    ch_in=stage_out_channels,
                    ch_out=ch_out,
                    stride=1,          # Block1+ 不下采样
                    shortcut=True,      # identity 短路
                    act=act,
                    variant=variant,
                    memory_allocator=self.memory_allocator,
                    block_idx=i,
                    fusion_module=fusion,
                    use_coordatt=use_coordatt,
                    memory_mode=memory_mode,
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]

        # Block0: 标准前向 + 缓存 branch2b 输出到 self.block0.cached_branch2b
        out = self.block0(x)
        # 提取 mem_0 + DMA buffer 初始化
        mem_0 = self._maybe_detach(self.block0.cached_branch2b)
        mem_0 = self.memory_allocator.select_memory(mem_0)

        
        # 预分配 DMA history buffer: (n_blocks, B, C_m, H, W)
        _, _, H_out, W_out = out.shape
        history_full = torch.zeros(
            self.n_blocks, B, self.memory_allocator.memory_channels,
            H_out, W_out, device=x.device, dtype=x.dtype,
        )
        # InPlaceSetSlice: 写入 mem_0 → 返回前缀视图（零拷贝）
        history_full, history_prefix = apply_inplace_set(
            (history_full, None), 0, mem_0,
        )#预分配的大张量，首次写入时为 None，mem_0 写到 buffer 的第 0 个槽位
        #history_full = [mem_0, 空, 空, 空, 空, 空]6 个槽位都有空间 history_prefix = history_full[:1] = [mem_0] 只看 1 条
        # ③ Block1~N: 逐层前向 + 历史写入
        #     DenseMemoryBottleNeck.forward 内部完成：
        #       - 从 branch2b 提取 mem_i
        #       - 与 history_prefix 融合
        #       - 将 mem_i 缓存到 self.cached_branch2b_mem
        for i, block in enumerate(self.blocks, start=1):
            out = block(out, history_prefix)  # 传入历史前缀，启用跨 block 记忆融合
            mem_i = self._maybe_detach(block.cached_branch2b_mem)
            history_full, history_prefix = apply_inplace_set(
                (history_full, history_prefix), i, mem_i,
            )

        return out

    def _maybe_detach(self, x: torch.Tensor) -> torch.Tensor:
        return x.detach() if self.history_detach else x


@register()
class PResNet_dense(nn.Module):
    """
    运行时生效的 dense PResNet 实现。

    这里的接口与独立版 PResNet_dense.py 保持一致，真正注册到工程里的也是这个类。
    工程默认导入链是 backbone/__init__.py -> presnet.PResNet_dense，而不是独立版文件。
    """

    def __init__(
        self,
        depth,
        variant='d',
        num_stages=4,
        return_idx=[0, 1, 2, 3],
        act='relu',
        freeze_at=0,
        freeze_norm=True,
        pretrained=False,
        local_model_dir='',

        dense_stages=(),

        dense_memory_ratio=0.25,
        dense_memory_groups=4,
        dense_tau=1.0,
        dense_history_detach=False,
        dense_fusion_mode='fixed_query',
        dense_memory_mode='concat',

        # Revision controls:
        # - coordatt_stages: apply CoordAtt (no memory fusion) to standard blocks of
        #   these stage numbers (e.g. [4, 5]); used for the CoordAtt-only control.
        # - dense_use_coordatt: whether DenseBlocks use CoordAtt (default True,
        #   matching legacy behaviour); set False for DHF-without-CoordAtt control.
        coordatt_stages=(),
        dense_use_coordatt=True,

        pretrained_load_mode='resnet_only',
        dense_log_init=True,
    ):
        super().__init__()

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
        block = BottleNeck if depth >= 50 else BasicBlock
 

        _out_channels = [block.expansion * v for v in ch_out_list]
        _out_strides = [4, 8, 16, 32]
        dense_stages = set(int(s) for s in dense_stages)
        coordatt_stages = set(int(s) for s in coordatt_stages)

        self.res_layers = nn.ModuleList()
        for i in range(num_stages):
            stage_num = i + 2
            out_ch = ch_out_list[i]
            stage_cls = DenseBlocks if stage_num in dense_stages else Blocks
            if stage_cls is DenseBlocks:
                # 只有被选中的 stage 才启用 dense memory，其余 stage 仍走标准 ResNet 路线。
                stage = stage_cls(
                    ch_in,
                    out_ch,
                    block_nums[i],
                    stage_num,
                    act=act,
                    variant=variant,
                    memory_ratio=dense_memory_ratio,
                    memory_groups=dense_memory_groups,
                    tau=dense_tau,
                    history_detach=dense_history_detach,
                    fusion_mode=dense_fusion_mode,
                    use_coordatt=dense_use_coordatt,
                    memory_mode=dense_memory_mode,
                )
            else:
                stage_block = BottleNeckwithCoordAtt if stage_num in coordatt_stages else block
                stage = stage_cls(
                    stage_block,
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
                log_prefix='PResNet_dense',
                verbose=dense_log_init,
            )


    def _freeze_parameters(self, m: nn.Module):
        for p in m.parameters():
            p.requires_grad = False

    def _freeze_norm(self, m: nn.Module):
        if isinstance(m, nn.BatchNorm2d) and not getattr(m, '_keep_bn_trainable', False):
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


class DenseParallelMemoryBlock(nn.Module):
    """
    后续 block 使用的全通道主干 + memory 旁路扩展块。

    - 主干块对整张特征做标准残差变换；
    - memory 分支只读取 block 输入的切片做 history query；
    - 主干输出全通道保留，再额外拼接 history 预测出的 memory 支路；
    - 最后用 EffectiveSELayer + 1x1 exit fuse 做整体混合，并压回原始 stage 宽度。
    """

    def __init__(
        self,
        block,
        memory_allocator:DenseMemoryAllocator,
        act='relu',
        variant='b',
        memory_norm='gn',
    ):
        super().__init__()
        self.memory_allocator = memory_allocator
        full_channels = int(self.memory_allocator.channels)
        if full_channels % block.expansion != 0:
            raise ValueError(
                f'channels={full_channels} 不能整除 block.expansion={block.expansion}'
            )
        full_base_channels = full_channels // block.expansion
        self.main_block = block(
            full_channels,
            full_base_channels,
            stride=1,
            shortcut=True,
            variant=variant,
            act=act,
        )
        #backbone_channels = self.memory_allocator.channels
        """ self.exit_attn = CoordAtt(
            backbone_channels,
            backbone_channels,
        ) """
        """   self.exit_fuse = ConvNormLayer(
            backbone_channels,
            self.memory_allocator.channels,
            1,
            1,
            act=act,
        )  """

    def forward(self, x, history=None):
        main_out = self.main_block(x)
        #fused = self.exit_attn(main_out)
        #fused = self.exit_fuse(main_out)
        #return fused
        return main_out

class DenseStageFusionGroup(nn.Module):
    """
    memory 分支使用的分组历史 bypass 预测器。

    旧切片 query 负责选择历史槽位，并与聚合后的历史特征一起预测
    一条附加到主干输出后的 memory 支路。
    """

    def __init__(
        self,
        history_slots,
        memory_channels,
        memory_groups,
        act='relu',
        slot_topk=2,
    ):
        super().__init__()
        self.history_slots = int(history_slots)#history_slots 是历史槽位数量
        self.memory_channels = int(memory_channels)#memory_channels 是 memory 分支的通道数，
        self.memory_groups = max(1, int(memory_groups))#memory_groups 是分组数量
        if self.memory_channels % self.memory_groups != 0:
            raise ValueError(
                f'memory_channels 必须能被 memory_groups 整除，收到 '
                f'{self.memory_channels} / {self.memory_groups}'
            )
        self.group_channels = self.memory_channels // self.memory_groups#group_channels 是每组的通道数
        #self.slot_topk = max(0, int(slot_topk))
        self.selector_norm = nn.GroupNorm(self.memory_groups, self.memory_channels)
        self.slot_selector = nn.Conv2d(
            self.memory_channels,
            self.memory_groups,
            kernel_size=1,
            stride=1,
            groups=self.memory_groups,
            bias=True,
        )#分组 1×1 卷积 输入通道数是 C_m 输出通道数是 croup，分组数也是 group。每个 group 只看自己那一小块 memory 通道，输出一个对应的分数 map。这个设计让每个 group 专注于自己负责的 memory 切片，减少了参数量和计算量，同时也引入了一定的结构化稀疏性，有助于模型学习到更明确的历史选择策略。
        self.base_norm = nn.GroupNorm(self.memory_groups, self.memory_channels)
        self.history_norm = nn.GroupNorm(self.memory_groups, self.memory_channels)
        self.act = get_activation(act)
        self.reduce = nn.Conv2d(
            self.memory_channels,
            self.memory_channels,
            kernel_size=1,
            stride=1,
            groups=self.memory_groups,
            bias=False,
        )
        self.mix = nn.Conv2d(
            self.memory_channels,
            self.memory_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=self.memory_channels,
            bias=False,
        )

    def _compute_slot_group_logits(self, current_mem, history_tensor):
        current_expand = current_mem.unsqueeze(1)#只在第 1 个维度插一个新轴 历史维度，这样 current_expand 的形状就是 B × 1 × C_m × H × W
        pair_tensor = torch.cat([current_expand, history_tensor], dim=1)#在历史维度上把 current_expand 和 history_tensor 拼起来，形成一个配对特征，形状是 B × (1+T) × C_m × H × W。这里的 idea 是让每条历史都和当前特征做配对，形成一个包含当前和历史信息的联合表示，后续卷积可以基于这个联合表示来评估每条历史的相关性。
        batch_size, history_slots, _, height, width = pair_tensor.shape
        pair_tensor = pair_tensor.reshape(batch_size * history_slots, self.memory_channels, height, width)#前两维 B 和 T 合并，方便后续分组 卷积处理。现在 pair_tensor 的形状是 (B*T) × C_m × H × W，每个样本的每条历史都被当作一个独立的样本来处理。
        pair_tensor = self.act(self.selector_norm(pair_tensor))#把 current/history 拼出来的配对特征做归一化，再做非线性激活
        slot_group_logits = self.slot_selector(pair_tensor)#每个 group 只看自己那一小块 current/history 通道，对应地产生 每个空间位置上，每个 group 的局部打分响应图 每个 group 的局部证据探头”。二选一的分组卷积让每个 group 专注于自己负责的 memory 切片，减少了参数量和计算量，同时也引入了一定的结构化稀疏性，有助于模型学习到更明确的历史选择策略。
        slot_group_logits = F.adaptive_avg_pool2d(slot_group_logits, 1).view(
            batch_size,
            history_slots,
            self.memory_groups,
        )#把每个 group 在整张特征图上的响应，压成一个全局平均分数。
        return slot_group_logits#每个样本 B 中，每条历史槽位 T，每个 group G，都有一个分数

    # def _apply_slot_topk(self, slot_group_logits):#先从所有历史槽位里选出前 topk 条历史，其余历史统一打成负无穷，这样后面做 softmax 时，被裁掉的历史权重就会接近 0。
    #     if self.slot_topk <= 0 or self.slot_topk >= self.history_slots:
    #         return slot_group_logits#没启用   保留的历史数已经大于等于全部历史数了，那也没必要裁了，直接返回原始分数
    #     topk = min(self.slot_topk, self.history_slots)
    #     topk_scores = slot_group_logits.mean(dim=-1)#把一条历史在所有 group 上的分数先求平均，压成一个单独的槽位总分。
    #     _, topk_indices = topk_scores.topk(topk, dim=1)
    #     mask = torch.zeros_like(topk_scores, dtype=torch.bool)
    #     mask.scatter_(1, topk_indices, True)
    #     return slot_group_logits.masked_fill(~mask.unsqueeze(-1), float('-inf'))

    def _predict_memory(self, query_mem, fused_mem):
        base_hat = self.base_norm(query_mem)
        history_hat = self.history_norm(fused_mem)
        predicted = torch.cat([base_hat, history_hat], dim=1)
        predicted = self.reduce(self.act(predicted))
        predicted = self.mix(self.act(predicted))
        return predicted

    def forward(self, cur_mem, history):
        if not history:
            return cur_mem
        if len(history) != self.history_slots:
            raise ValueError(
                f'DenseStageFusionGroup 期望 {self.history_slots} 条历史，收到 {len(history)}'
            )

        history_tensor = torch.stack(history,dim=1)#把所有候选历史正式放到同一个张量里，后面统一算权重、统一聚合
        slot_group_logits = self._compute_slot_group_logits(cur_mem, history_tensor)#B×T×G，先算出每条历史在每个 group 上的打分
        #slot_group_logits = self._apply_slot_topk(slot_group_logits)

        batch_size, _, _, height, width = history_tensor.shape
        history_groups = history_tensor.contiguous().view(
            batch_size,
            self.history_slots,
            self.memory_groups,
            self.group_channels,
            height,
            width,
        )#原来的 history_tensor  把它拆成 B × T × G × (C_m/G) × H × W，方便后续按 group 聚合
        group_weights = torch.softmax(slot_group_logits, dim=1)#沿着历史维做，输出仍然是每条历史在每个group上的权重都经过 softmax 归一化了
        fused_groups = (history_groups * group_weights.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)).sum(dim=1)#加 3 个新维度 沿着历史维 T 求和
        fused_mem = fused_groups.contiguous().view(batch_size, self.memory_channels, height, width)#把 group 维和 group 内通道维重新并回去，恢复成标准 4 维特征图
        return self._predict_memory(cur_mem, fused_mem)
    
        """ 

class DenseStageFusionSE(nn.Module):
    #保留给对比实验的 SE history 融合器，默认主路径并不使用它。

    def __init__(self, history_slots, growth_channels, output_channels, act='relu', gate_init=0.0):
        super().__init__()
        self.history_slots = int(history_slots)
        if self.history_slots <= 0:
            raise ValueError(f'history_slots 必须为正数，收到 {history_slots}')
        self.norm = nn.BatchNorm2d(growth_channels)
        self.act = get_activation(act)
        self.expand = nn.Conv2d(growth_channels, output_channels, kernel_size=1, stride=1, bias=False)
        self.channel_gate = nn.Parameter(
            torch.full((1, output_channels, 1, 1), float(gate_init))
        )
        self.se = nn.Sequential(
            nn.Conv2d(growth_channels, growth_channels, kernel_size=1),
            get_activation(act),
            nn.Sigmoid(),
        )

    def forward(self, x, history):
        if not history:
            return x
        if len(history) != self.history_slots:
            raise ValueError(
                f'DenseStageFusionSE 期望 {self.history_slots} 条历史，收到 {len(history)}'
            )
        processed_history = []
        for history_feature in history:
            normalized = self.norm(history_feature)
            channel_weight = self.se(normalized.mean((2, 3), keepdim=True))
            processed_history.append(normalized * channel_weight)
        stacked = torch.stack(processed_history, dim=1)
        fused = stacked.sum(dim=1)
        fused = self.expand(self.act(fused))
        return x + self.channel_gate * fused
    """