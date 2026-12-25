import math

from typing import List, Tuple
import torch
import numpy as np
import torch.nn as nn
import torch_dct as DCT
import torch.nn.functional as F
import logging
import sys
from einops import rearrange #repeat
from mmdet.models import necks
from VMamba.classification.models.vmamba import SS2D
# Replace mmcv BaseModule/auto_fp16 with lightweight local substitutes
try:
    from mmcv.runner import BaseModule, auto_fp16
except Exception:
    class BaseModule(nn.Module):
        """Minimal BaseModule replacement that accepts `init_cfg` like mmcv's BaseModule.

        This preserves compatibility with calls like `super(...).__init__(init_cfg)`
        used throughout this file while delegating actual module behavior to nn.Module.
        """
        def __init__(self, init_cfg=None):
            super(BaseModule, self).__init__()
            self.init_cfg = init_cfg

    def auto_fp16(*args, **kwargs):
        def _noop(func):
            return func
        return _noop
# Lightweight pure-PyTorch replacement for mmcv.cnn.ConvModule.
class ConvModule(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 padding=0,
                 dilation=1,
                 groups=1,
                 bias=True,
                 conv_cfg=None,
                 norm_cfg=None,
                 act_cfg=None,
                 inplace=False):
        super(ConvModule, self).__init__()
        self.conv = nn.Conv2d(in_channels,
                              out_channels,
                              kernel_size,
                              stride=stride,
                              padding=padding,
                              dilation=dilation,
                              groups=groups,
                              bias=bias)
        layers = [self.conv]

        # norm_cfg may be a dict like {'type':'GN','num_groups':32} or a short string
        if norm_cfg:
            if isinstance(norm_cfg, dict):
                ntype = norm_cfg.get('type', '').lower()
                if 'group' in ntype or ntype in ('gn', 'groupnorm'):
                    num_groups = norm_cfg.get('num_groups', 32)
                    layers.append(nn.GroupNorm(num_groups, out_channels))
                elif 'batch' in ntype or ntype in ('bn', 'batchnorm'):
                    layers.append(nn.BatchNorm2d(out_channels))
            elif isinstance(norm_cfg, str):
                ntype = norm_cfg.lower()
                if 'group' in ntype or ntype == 'gn':
                    layers.append(nn.GroupNorm(32, out_channels))
                elif 'batch' in ntype or ntype == 'bn':
                    layers.append(nn.BatchNorm2d(out_channels))

        # act_cfg may be a dict like {'type':'ReLU','inplace':False} or a string
        if act_cfg:
            if isinstance(act_cfg, dict):
                atype = act_cfg.get('type', 'ReLU').lower()
                inplace = act_cfg.get('inplace', inplace)
            else:
                atype = str(act_cfg).lower()
            if 'relu' in atype:
                layers.append(nn.ReLU(inplace=inplace))
            elif 'leaky' in atype:
                layers.append(nn.LeakyReLU(inplace=inplace))
            elif 'sigmoid' in atype:
                layers.append(nn.Sigmoid())

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


__all__ =['HS-FPN']

#------------------------------------------------------------------#
# Spatial Path of HFP
# Only p1&p2 use dct to extract high_frequency response
#------------------------------------------------------------------#
class DctSpatialInteraction(BaseModule):
    # 中文注释：
    # DctSpatialInteraction 实现空间高频交互模块。
    # - 当 isdct=True 时：
    #     1) 对输入 x 做 2D DCT（频域变换），得到频域表示 idct（注意：变量名与 mmcv/tensor 库无关）。
    #     2) 通过 _compute_weight 生成一个二值/权重掩码，在频域中置零低频区域（左上角区域），保留高频响应。
    #     3) 将掩码应用到频域表示后做逆 DCT，得到空间注意力图 dct_，最后与原始 x 相乘输出加权结果。
    # - 当 isdct=False 时：使用一个 1x1 卷积产生单通道空间权重，再经 sigmoid 与 x 相乘。
    # 参数说明：
    # - in_channels: 输入特征的通道数（用于构造 1x1 conv）。
    # - ratio: 二元元组 (r_h, r_w)，表示在频域中将多少比例的低频区域置零（例如 (0.25,0.25) 表示屏蔽左上角 25% * 25% 的低频）。
    # - isdct: 是否使用 DCT 分支（True 使用 DCT；False 使用普通 1x1 卷积分支）。
    # 注意事项（重要）：
    # 1) 当 isdct=True 时，必须提供非空的 ratio，否则 _compute_weight 中的 ratio[0]/ratio[1 会失败。
    # 2) _compute_weight 返回的 weight 形状为 (H, W)，在应用到 DCT 张量前应扩展为 (1,1,H,W) 并与输入张量保持相同的 device 和 dtype。
    # 3) 真实运行 DCT 分支需要外部库 `torch_dct`；如果环境中缺失，该分支会在调用时抛出异常。
    def __init__(self,
                in_channels,
                ratio,
                isdct = True,
                init_cfg=dict(
                    type='Xavier', layer='Conv2d', distribution='uniform')):
        super(DctSpatialInteraction, self).__init__(init_cfg)
        self.ratio = ratio
        self.isdct = isdct # true when in p1&p2 # false when in p3&p4
        if not self.isdct:
            self.spatial1x1 = nn.Sequential(
            *[ConvModule(in_channels, 1, kernel_size=1, bias=False)]
        )

    def forward(self, x):
        # x: (N, C, H, W)
        _, _, h0, w0 = x.size()
        if not self.isdct:
            # 非 DCT 分支：用 1x1 conv 生成单通道空间权重
            return x * torch.sigmoid(self.spatial1x1(x))

        # DCT 分支：将输入变换到频域，屏蔽低频后逆变换得到空间掩码
        if self.ratio is None:
            # 明确报错，避免后续难以定位的索引错误
            raise ValueError('DctSpatialInteraction: ratio must be provided when isdct=True')
        # 为避免 cuFFT 在 fp16 下对非 2^n 大小的限制，把 DCT 运算在 fp32 下执行，
        # 然后将结果转换回输入的 dtype 以继续后续计算。
        x_fp32 = x if x.dtype == torch.float32 else x.float()
        idct = DCT.dct_2d(x_fp32, norm='ortho')
        # 生成频域掩码（cpu tensor），在应用前转换到与 x_fp32 相同的 device 与 dtype
        weight = self._compute_weight(h0, w0, self.ratio).to(x.device, dtype=x_fp32.dtype)
        # 注意：idct 的形状为 (N, C, H, W)，因此需要扩展为 (1,1,H,W) 再 broadcast
        weight = weight.unsqueeze(0).unsqueeze(0).expand_as(idct)
        dct = idct * weight # 在频域中滤除低频特征
        dct_ = DCT.idct_2d(dct, norm='ortho') # 逆变换回空间域，作为注意力掩码
        # 转换回原始 dtype 后与原始输入相乘
        dct_ = dct_.to(x.dtype)
        return x * dct_

    def _compute_weight(self, h, w, ratio):
        # 生成频域掩码：在左上角 (h0, w0) 区域置零（代表低频被屏蔽），其余为 1。
        # 返回张量形状为 (H, W)，不含 batch/channel 维度。
        h0 = int(h * ratio[0])
        w0 = int(w * ratio[1])
        weight = torch.ones((h, w), requires_grad=False)
        weight[:h0, :w0] = 0
        return weight

# class DctSpatialInteraction_fft(BaseModule):#幅相
#     """
#     [MOD] 频域高频强化与抑噪（幅相调制）

#     理论依据（简要）：
#     1) rFFT 将特征分解为幅度 a 与相位 p。
#        - 低频：亮度场/全局结构；高频：边缘/纹理/噪声。
#     2) 高频软阈值（Donoho soft-threshold）：
#        a_high' = max(a_high - tau, 0) 可抑制小幅噪声、保留真实边缘。
#     3) 高频增益：a = a_low + gain * a_high' 用于边界强化。
#     4) 相位残差：p = p + alpha * f(p) 减小相位偏移带来的条纹伪影。

#     实现细节：
#     - 连续掩码：mask = sigmoid((r - cutoff)/slope)，避免硬切分振铃。
#     - 通道阈值：hf_tau 为 [1,C,1,1]，更细粒度去噪。
#     - 缓存掩码：按 (H,W,dtype,device) 复用，减少开销。
#     """
#     def __init__(self,
#                 in_channels,
#                 hf_cutoff=0.2,#半径阈值，决定哪些频率算高频（自动模式下不使用）
#                 hf_gain=1.0,#高频增益，强化边缘细节（自动模式下不使用）
#                 hf_tau=0.1,#软阈值，抑制高频噪声（自动模式下不使用）
#                 hf_slope=0.1,#掩码陡峭度，控制高频分割连续性（自动模式下不使用）
#                 init_cfg=dict(
#                     type='Xavier', layer='Conv2d', distribution='uniform')
#                 ):
#         super(DctSpatialInteraction_fft, self).__init__(init_cfg)

#         # [MOD] 兼容旧参数：自动策略不使用，保留为只读记录
#         self._deprecated_hf_cutoff = float(hf_cutoff)  # 高频率半径阈值 (0~0.5)
#         self._deprecated_hf_gain = float(hf_gain)      # 高频增益（自动模式下不使用）
#         self._deprecated_hf_tau = float(hf_tau)        # 软阈值（自动模式下不使用）
#         self._deprecated_hf_slope = float(hf_slope)    # 掩码陡峭度（自动模式下不使用）
#         # [MOD] 缓存频率半径网格（新增）
#         self.register_buffer('_hf_rgrid', torch.empty(0), persistent=False)
#         self._hf_rgrid_hw = None
#         self._hf_rgrid_dtype = None
#         self._hf_rgrid_device = None
#         # self.select1 = nn.Sequential(
#         #      nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=3, stride=1, padding=1),
#         #      nn.LeakyReLU(0.1, inplace=True),
#         #      nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=3, stride=1, padding=1),
#         #      nn.LeakyReLU(0.1, inplace=True),
#         # ) 
#         self.select2 = nn.Sequential(
#             nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=3, stride=1, padding=1),
#             nn.LeakyReLU(0.1, inplace=True),
#             # nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=3, stride=1, padding=1),
#             # nn.LeakyReLU(0.1, inplace=True),
#         )
#         # channel attention (reuse SCSA channel attention path if possible)
#         self.channel_attn = SCSAPlug(dim=in_channels) 
#     # [MOD] 高频掩码构建（新增）
#     def _build_freq_radius(self, h, w, device, dtype):
#         # rfft2: 输出宽度为 w//2+1，只包含非负频率
#         if (
#             self._hf_rgrid.numel() > 0
#             and self._hf_rgrid_hw == (h, w)
#             and self._hf_rgrid_dtype == dtype
#             and self._hf_rgrid_device == device
#         ):
#             return self._hf_rgrid
#         # 使用与 rfft2 一致的频率网格（更精确的半谱坐标）
#         fy = torch.fft.fftfreq(h, d=1.0, device=device, dtype=dtype).abs()
#         fx = torch.fft.rfftfreq(w, d=1.0, device=device, dtype=dtype)
#         yy, xx = torch.meshgrid(fy, fx, indexing='ij')
#         r = torch.sqrt(xx * xx + yy * yy)
#         #缓存机制
#         self._hf_rgrid = r
#         self._hf_rgrid_hw = (h, w)
#         self._hf_rgrid_dtype = dtype
#         self._hf_rgrid_device = device
#         return r  # (H, W//2+1)

#     def _compute_auto_params(self, a, r):
#         """根据输入频谱自适应估计 cutoff/slope/gain/tau，避免人为设置。"""
#         # a: (N,C,H,W//2+1), r: (H,W//2+1)
#         with torch.no_grad():
#             # 计算频谱能量（简化版，避免排序/分桶/分位数）
#             a_mean = a.mean(dim=(0, 1))  # (H, W//2+1)
#             energy = a_mean * a_mean

#             # --- 简化 cutoff：能量加权的频率均值 ---
#             e_sum = energy.sum().clamp_min(1e-6)
#             cutoff = (r * energy).sum() / e_sum
#             # 简化 slope：使用 r 的标准差，避免分位数计算
#             slope = r.std().clamp_min(1e-6) * 0.35

#             # 先构建掩码用于估计高低频统计
#             mask = torch.sigmoid((r - cutoff) / slope).to(dtype=a.dtype)
#             mask = mask.unsqueeze(0).unsqueeze(0)
#             a_low = a * (1.0 - mask)
#             a_high = a * mask

#             # 高频阈值：用标准差近似（按通道）
#             a_high_std = a_high.std(dim=(-2, -1), keepdim=True)
#             tau = a_high_std.mean(dim=0, keepdim=True)
#             # tau 下限：用全局幅值均值的比例，避免高频过稀导致 tau≈0
#             a_mean_all = a.mean(dim=(-2, -1), keepdim=True).mean(dim=0, keepdim=True)
#             tau_min = (a_mean_all * 0.05).clamp_min(1e-6)
#             tau = torch.maximum(tau, tau_min)
#             # 进一步降低软阈值，保留细节
#             tau = tau * 0.6

#             # 高频增益：根据高低频能量比自适应
#             low_mean = a_low.mean().clamp_min(1e-6)
#             high_mean = a_high.mean().clamp_min(1e-6)
#             ratio = (low_mean / high_mean).clamp(1e-6, 1e6)
#             gain = torch.sqrt(ratio)

#             # 提高增益上限以强化高频细节
#             gain_max = torch.log1p(ratio) * 1.3 + 1.1
#             gain = torch.clamp(gain, 0.75, gain_max)

#         return cutoff, slope, gain, tau

#     def forward(self, x):
#         # x: (N, C, H, W)
#         _, _, h0, w0 = x.size()
#         skip = x
#         # use fp32 for FFT stability, then cast back to input dtype
#         x_fp32 = x if x.dtype == torch.float32 else x.float()
#         y = torch.fft.rfft2(x_fp32)
#         a = torch.abs(y) + 1e-8
#         p = torch.angle(y)
#         # [MOD] 高频软阈值（仅作用于高频部分，低频保留）
#         r = self._build_freq_radius(h0, w0, a.device, a.dtype)
#         cutoff, slope, hf_gain, tau = self._compute_auto_params(a, r)
#         # [MOD] 高频掩码（连续）
#         mask = torch.sigmoid((r - cutoff) / slope).to(dtype=a.dtype)
#         mask = mask.unsqueeze(0).unsqueeze(0)  # (1,1,H,W//2+1)
#         a_low = a * (1.0 - mask)
#         a_high = a * mask
#         # soft-threshold: max(a_high - tau, 0) 把小幅噪声压掉，保留显著边缘
#         a_high = torch.relu(a_high - tau)
#         # 重构频谱
#         real_high = (hf_gain * a_high) * torch.cos(p)
#         imag_high = (hf_gain * a_high) * torch.sin(p)
#         out_high = torch.complex(real_high, imag_high) + 1e-8
#         out_high = torch.fft.irfft2(out_high, s=(h0, w0), norm='backward').to(x.dtype) + 1e-8
#         out_high_conv = self.select2(out_high)
#         # apply channel attention (skip spatial branch)  
#         out_high_channel = self.channel_attn._channel_self_attention(out_high_conv)
#         out= out_high_conv+ out_high_channel+ skip
#         return out

class DctSpatialInteraction1(BaseModule):#离散余弦变换，最终在论文中使用的版本 HS3_HybridEncoder
    def __init__(self,
                in_channels,
                ratio=(0.20, 0.20),
                #patch=(8, 8),
                init_cfg=dict(
                    type='Xavier', layer='Conv2d', distribution='uniform')
                ):
        super(DctSpatialInteraction1, self).__init__(init_cfg)
        self.ratio = ratio
        # self.h = patch[0]
        # self.w = patch[1]
      
        self.select2 = nn.Sequential(
             nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=3, stride=1, padding=1),
             nn.LeakyReLU(0.1, inplace=True),
             nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=3, stride=1, padding=1),
             nn.LeakyReLU(0.1, inplace=True),
        )
        self.channel_attn = SCSAPlug(dim=in_channels,down_sample_mode="avg") 
        self.hf_gate_conv = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.hf_gate_attn = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
  
    def _compute_mask(self, h, w, ratio):
        # ratio: (r_h, r_w) 或 [(r_h1, r_w1), (r_h2, r_w2), (r_h3, r_w3), (r_h4, r_w4)]
        
        # 单一 ratio
        h0 = int(h * ratio[0])
        w0 = int(w * ratio[1])
        mask = torch.ones((h, w), requires_grad=False)
        mask[:h0, :w0] = 0
        return mask

    def forward(self, x, region_gain=None):
        n, c, h, w = x.size()
        skip = x
        x_fp32 = x if x.dtype == torch.float32 else x.float()
        idct = DCT.dct_2d(x_fp32, norm='ortho')
        # ratio: (r_h, r_w) 或 [(r_h1, r_w1), ...]
        mask = self._compute_mask(h, w, self.ratio).to(x.device, dtype=x_fp32.dtype)
        #加高频掩码
        weight = mask.view(1,1, h, w).expand_as(idct)
        dct = idct * weight
        dct_ = DCT.idct_2d(dct, norm='ortho')
        dct_ = dct_.to(x.dtype)
        out_high = skip * dct_
        out_high_conv = self.select2(out_high)
        out_high_channel = self.channel_attn._channel_self_attention(out_high_conv)
        
        a = self.hf_gate_conv * out_high_conv
        b = self.hf_gate_attn * out_high_channel
        if region_gain is None:
            return skip + a + b
        return skip + region_gain * a + region_gain * b
class DctSpatialInteraction_fft_SMSA(BaseModule):
    # 中文注释：FFT+SCSA 融合版
    # 1) 先通过 DctSpatialInteraction_fft 在频域做幅度/相位调制，增强高频细节与结构信息；
    # 2) 再通过 SCSAPlug 做空间-通道联合注意力，强化多尺度空间语义与通道依赖；
    # 3) 若通道数不满足 4 的倍数（SCSA 4 路分组要求），则退化为 Identity。
    # 输入/输出：NCHW -> NCHW
    def __init__(self,
                in_channels,
                ratio=(0.20, 0.20),
                init_cfg=dict(
                    type='Xavier', layer='Conv2d', distribution='uniform')):
        super(DctSpatialInteraction_fft_SMSA, self).__init__(init_cfg)
        self.ratio = tuple(ratio) if ratio is not None else (0.20, 0.20)
        self.fft = DctSpatialInteraction1(in_channels, ratio=self.ratio)
        
    def forward(self, x):
        x = self.fft(x) 
        return x
# -----------------------------
# SADCTSC: DCT高频掩码+SCSA2D空间-通道注意力
class SADCTSC(nn.Module):
    """
    SADCTSC: DCT高频掩码+SCSA2D空间-通道注意力
    支持ratio为4组列表（每组对应通道组），每组独立掩码。
    输入输出: (N, C, H, W)
    """
    def __init__(self, in_channels, ratio=[(0.2,0.2)]*4, group_num=4, head_num=1, window_size=7, group_kernel_sizes=[1,3,5,7], down_sample_mode="avg", gate="sigmoid"):
        super().__init__()
        assert in_channels % group_num == 0, 'in_channels必须能被group_num整除'
        self.in_channels = in_channels
        self.group_num = group_num
        self.ratio = ratio
        self.group_ch = in_channels // group_num
        # SCSA2D参数
        self.head_num = head_num
        self.window_size = window_size
        self.group_kernel_sizes = group_kernel_sizes
        self.down_sample_mode = down_sample_mode
        self.gate = gate
        # SCSA2D核心
        self.spatial_attn = nn.ModuleList([
            nn.Conv2d(self.group_ch, self.group_ch, k, padding=k//2, groups=self.group_ch)
            for k in group_kernel_sizes
        ])
        # 为每组分配独立的 GroupNorm，通道数为 group_ch
        self.gn = nn.ModuleList([
            nn.GroupNorm(1, self.group_ch) for _ in range(self.group_num)
        ])
        self.gate_act = nn.Sigmoid() if gate=="sigmoid" else nn.Tanh()

        self.channel_attn = SCSA2D(dim=in_channels,down_sample_mode="avg") 
        self.hf_gate_conv = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.hf_gate_attn = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def _compute_mask(self, h, w, device, dtype):
        """生成静态高频掩码，按ratio分组，输出shape=(group_num, h, w)"""
        masks = []
        for r in self.ratio:
            h0 = int(h * r[0])
            w0 = int(w * r[1])
            m = torch.ones((h, w), device=device, dtype=dtype)
            m[:h0, :w0] = 0
            masks.append(m)
        mask = torch.stack(masks, dim=0)
        return mask

    
    def _spatial_attn_branch(self, group_idx, group_x):
        """空间注意力分支（单组）"""
        spa = self.spatial_attn[group_idx](group_x)
        # 按组调用对应的 GroupNorm
        a = self.gate_act(self.gn[group_idx](spa))
        return group_x * a

    def _spatial_freq_fusion(self, group_idx, group_x, h, w, n, dtype, device):
        """单组空间-频率融合主流程（静态掩码）"""
        # 1. 空间注意力
        x_spa = self._spatial_attn_branch(group_idx, group_x)
        # 2. DCT变换
        x_fp32 = x_spa if x_spa.dtype == torch.float32 else x_spa.float()
        idct = DCT.dct_2d(x_fp32, norm='ortho')
        # 3. 静态高频掩码
        mask = self._compute_mask(h, w, device, x_fp32.dtype)  # (group_num, h, w)
        m = mask[group_idx]  # (h, w)
        m = m.unsqueeze(0).expand(self.group_ch, h, w)
        wgt = m.unsqueeze(0).expand(n, self.group_ch, h, w)
        # 4. 掩码作用与逆DCT
        dct = idct * wgt
        dct_ = DCT.idct_2d(dct, norm='ortho')
        dct_ = dct_.to(dtype)
        # 5. 空间-频率融合输出
        return group_x * dct_
    
    def forward(self, x):
        n, c, h, w = x.size()
        skip = x
        assert c == self.in_channels
        groups = torch.split(x, self.group_ch, dim=1)
        spa_outs = [self._spatial_freq_fusion(i, g, h, w, n, x.dtype, x.device) for i, g in enumerate(groups)]
        out_high = torch.cat(spa_outs, dim=1)
        out_high_channel = self.channel_attn._channel_self_attention(out_high)
        out = skip + self.hf_gate_conv * out_high + self.hf_gate_attn * out_high_channel
        return  out
    
class SCSA2D(nn.Module):
    """
    SCSA 2.0 (2D version):
    - Spatial attention uses multi-kernel 2D depthwise convs (no H/W separation).
    - Channel self-attention reuses the same PCSA as SCSAPlug.

    Input/Output: (B, C, H, W) -> (B, C, H, W)
    """

    def __init__(
        self,
        dim: int,
        head_num: int = 1,
        window_size: int = 7,
        group_kernel_sizes: List[int] = [3, 5, 7, 9],
        down_sample_mode: str = "avg",
        gate: str = "sigmoid",
    ):
        super().__init__()
        assert dim % 4 == 0, "dim must be divisible by 4 (for 4-way split in SMSA)."
        assert head_num >= 1 and dim % head_num == 0, "dim must be divisible by head_num."

        self.dim = dim
        self.head_num = head_num
        self.head_dim = dim // head_num
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.window_size = window_size
        self.down_sample_mode = down_sample_mode

        # --- 2D SMSA (multi-kernel depthwise convs) ---
        group_ch = dim // 4
        k1, k2, k3, k4 = group_kernel_sizes
        self.dw2d_1 = nn.Conv2d(group_ch, group_ch, k1, padding=k1 // 2, groups=group_ch)
        self.dw2d_2 = nn.Conv2d(group_ch, group_ch, k2, padding=k2 // 2, groups=group_ch)
        self.dw2d_3 = nn.Conv2d(group_ch, group_ch, k3, padding=k3 // 2, groups=group_ch)
        self.dw2d_4 = nn.Conv2d(group_ch, group_ch, k4, padding=k4 // 2, groups=group_ch)

        self.gn = nn.GroupNorm(4, dim)
        self.gate = nn.Sigmoid() if gate == "sigmoid" else nn.Tanh()

        # --- PCSA (channel self-attention) ---
        if down_sample_mode == "avg":
            self.pool = nn.AvgPool2d(kernel_size=window_size, stride=window_size)
        else:
            self.pool = nn.MaxPool2d(kernel_size=window_size, stride=window_size)

        self.pre = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(1, dim)

        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.k = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.v = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, bias=True)

    def _spatial_multi_semantic_attn(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        group_ch = c // 4

        g1, g2, g3, g4 = torch.split(x, group_ch, dim=1)
        y = torch.cat([
            self.dw2d_1(g1),
            self.dw2d_2(g2),
            self.dw2d_3(g3),
            self.dw2d_4(g4),
        ], dim=1)

        a = self.gate(self.gn(y))
        return x * a

    def _channel_self_attention(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape

        y = self.pool(x)
        y = self.pre(y)
        y = self.norm(y)

        q = self.q(y)
        k = self.k(y)
        v = self.v(y)

        heads = self.head_num
        hdim = self.head_dim
        n_tokens = q.shape[2] * q.shape[3]

        def to_bhcn(t: torch.Tensor) -> torch.Tensor:
            return t.view(b, heads, hdim, n_tokens)

        qh = to_bhcn(q)
        kh = to_bhcn(k)
        vh = to_bhcn(v)

        attn = torch.matmul(qh, kh.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, vh)

        out = out.view(b, c, q.shape[2], q.shape[3])
        out = self.proj(out)
        out = F.interpolate(out, size=(h, w), mode="nearest")
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_spa = self._spatial_multi_semantic_attn(x)
        x_cha = self._channel_self_attention(x_spa)
        return x_spa + x_cha

#------------------------------------------------------------------#
# Channel Path of HFP
# Only p1&p2 use dct to extract high_frequency response
#------------------------------------------------------------------#
class DctChannelInteraction(BaseModule):
    def __init__(self,
                in_channels, 
                patch,
                ratio,
                isdct=True,
                init_cfg=dict(
                    type='Xavier', layer='Conv2d', distribution='uniform')
                ):
        super(DctChannelInteraction, self).__init__(init_cfg)
        self.in_channels = in_channels
        self.h = patch[0]
        self.w = patch[1]
        self.ratio = ratio
        self.isdct = isdct
        self.channel1x1 = nn.Sequential(
            *[ConvModule(in_channels, in_channels, kernel_size=1, groups=32, bias=False)],
        )
        self.channel2x1 = nn.Sequential(
            *[ConvModule(in_channels, in_channels, kernel_size=1, groups=32, bias=False)],
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        n, c, h, w = x.size()
        # Use fp32 for DCT/IDCT to avoid cuFFT fp16 size restrictions
        x_fp32 = x if x.dtype == torch.float32 else x.float()
        idct = DCT.dct_2d(x_fp32, norm='ortho')
        weight = self._compute_weight(h, w, self.ratio).to(x.device, dtype=x_fp32.dtype)
        weight = weight.view(1, h, w).expand_as(idct)
        dct = idct * weight # filter out low-frequency features 
        dct_ = DCT.idct_2d(dct, norm='ortho') 

        # convert back to original dtype before continuing
        dct_ = dct_.to(x.dtype)
        amaxp = F.adaptive_max_pool2d(dct_, (self.h, self.w))
        aavgp = F.adaptive_avg_pool2d(dct_, (self.h, self.w))       
        amaxp = torch.sum(self.relu(amaxp), dim=[2,3]).view(n, c, 1, 1)
        aavgp = torch.sum(self.relu(aavgp), dim=[2,3]).view(n, c, 1, 1)

        # channel = torch.cat([self.channel1x1(aavgp), self.channel1x1(amaxp)], dim = 1) # TODO: The values of aavgp and amaxp appear to be on different scales. Add is a better choice instead of concate.
        channel = self.channel1x1(amaxp) + self.channel1x1(aavgp) # 2025 03 15 szc 
        return x * torch.sigmoid(self.channel2x1(channel))
        
    def _compute_weight(self, h, w, ratio):
        h0 = int(h * ratio[0])
        w0 = int(w * ratio[1])
        weight = torch.ones((h, w), requires_grad=False)
        weight[:h0, :w0] = 0
        return weight  

class FB(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.select1 = nn.Sequential(
            nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=1, stride=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=1, stride=1),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.select2 = nn.Sequential(
            nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x):  # 输入 BHWC 输出 BHWC
        B, H, W, C = x.shape
        skip = x
        x = x.permute(0, 3, 1, 2).contiguous()
        y = torch.fft.rfft2(x) + 1e-8
        a = torch.abs(y)
        p = torch.angle(y)
        a = self.select1(a)
        p = self.select2(p)
        real = a * torch.cos(p)
        imag = a * torch.sin(p)
        out = torch.complex(real, imag) + 1e-8
        out = torch.fft.irfft2(out, s=(H, W), norm='backward') + 1e-8
        out = torch.abs(out) + 1e-8

        out = out.permute(0, 2, 3, 1).contiguous()
        out = out + skip

        return out 




#------------------------------------------------------------------#
# High Frequency Perception Module HFP
#------------------------------------------------------------------#
class HFP(BaseModule):
    def __init__(self, 
                in_channels,
                ratio,
                patch = (8,8),
                isdct = True,
                init_cfg=dict(
                    type='Xavier', layer='Conv2d', distribution='uniform')):
        super(HFP, self).__init__(init_cfg)
        self.spatial = DctSpatialInteraction(in_channels, ratio=ratio, isdct = isdct) 
        self.channel = DctChannelInteraction(in_channels, patch=patch, ratio=ratio, isdct = isdct)
        self.out =  nn.Sequential(
            *[ConvModule(in_channels, in_channels, kernel_size=3, padding=1),
            nn.GroupNorm(32, in_channels)]
            )
    def forward(self, x):
        spatial = self.spatial(x) # output of spatial path
        channel = self.channel(x) # output of channel path
        # 原始融合：直接相加（保留原行为）
        fusion = spatial + channel
        return self.out(fusion)




""" class MFB(nn.Module):
    def __init__(
            self,
            hidden_dim: int = 0,
            drop_path: float = 0,
            attn_drop_rate: float = 0,
            d_state: int = 16,
            mlp_ratio: float = 2.,
            **kwargs,
    ):
        super().__init__()
        self.skip_scale_rgb = nn.Parameter(torch.ones(hidden_dim))
        self.skip_scale_ir = nn.Parameter(torch.ones(hidden_dim))
        self.ln_rgb = nn.LayerNorm(hidden_dim)
        self.ln_ir = nn.LayerNorm(hidden_dim)
        self.ln_mid = nn.LayerNorm(hidden_dim)
        self.ssm1 = single_SS2D_MFB(d_model=hidden_dim, d_state=d_state, expand=mlp_ratio, dropout=attn_drop_rate,
                                    **kwargs)
        self.ssm2 = single_SS2D_MFB(d_model=hidden_dim, d_state=d_state, expand=mlp_ratio, dropout=attn_drop_rate,
                                    **kwargs)
        self.in_proj_mid = nn.Linear(hidden_dim, int(hidden_dim * mlp_ratio))
        self.conv2d = nn.Conv2d(
            in_channels=int(hidden_dim * mlp_ratio),
            out_channels=int(hidden_dim * mlp_ratio),
            groups=int(hidden_dim * mlp_ratio),
            bias=True,
            kernel_size=3,
            padding=(3 - 1) // 2,
        )
        self.sigmoid = nn.Sigmoid()
        self.out_proj = nn.Linear(int(hidden_dim * mlp_ratio), hidden_dim)
        self.drop_path = DropPath(drop_path)

    def forward(self, rgb, ir, mid):
        # print(self.skip_scale_rgb.shape)
        rgb = rgb.permute(0, 2, 3, 1).contiguous()
        ir = ir.permute(0, 2, 3, 1).contiguous()
        mid = mid.permute(0, 2, 3, 1).contiguous()
        out1 = rgb
        out2 = ir
        rgb = self.ln_rgb(rgb)
        ir = self.ln_ir(ir)
        mid = self.ln_mid(mid)
        mid = rgb + ir + mid
        mid = self.in_proj_mid(mid)
        mid = mid.permute(0, 3, 1, 2).contiguous()
        mid = self.conv2d(mid)
        mid = mid.permute(0, 2, 3, 1).contiguous()
        w = self.sigmoid(mid)
        rgb = self.ssm1(rgb)
        ir = self.ssm2(ir)
        out3 = rgb * w + ir * (1 - w)
        result = self.out_proj(out3) + out1 * self.skip_scale_rgb + out2 * self.skip_scale_ir
        result = result.permute(0, 3, 1, 2).contiguous()
        return result
 """
#------------------------------------------------------------------#
# Spatial Dependency Perception Module SDP
#------------------------------------------------------------------#
class SDP(BaseModule):
    def __init__(self,
                dim=256,
                inter_dim=None,
                init_cfg=dict(
                    type='Xavier', layer='Conv2d', distribution='uniform')):
        super(SDP, self).__init__(init_cfg)
        self.inter_dim=inter_dim
        if self.inter_dim == None:
            self.inter_dim = dim
        self.conv_q = nn.Sequential(*[ConvModule(dim, self.inter_dim, 1, padding=0, bias=False), nn.GroupNorm(32,self.inter_dim)])
        self.conv_k = nn.Sequential(*[ConvModule(dim, self.inter_dim, 1, padding=0, bias=False), nn.GroupNorm(32,self.inter_dim)])
        self.softmax = nn.Softmax(dim=-1)
    def forward(self, x_low, x_high, patch_size):
        b_, _, h_, w_ = x_low.size()
        q = rearrange(self.conv_q(x_low), 'b c (h p1) (w p2) -> (b h w) c (p1 p2)', p1=patch_size[0], p2=patch_size[1])
        q = q.transpose(1,2) # 1,4096,128
        k = rearrange(self.conv_k(x_high), 'b c (h p1) (w p2) -> (b h w) c (p1 p2)', p1=patch_size[0], p2=patch_size[1])
        attn = torch.matmul(q, k) # 1, 4096, 1024
        attn = attn / np.power(self.inter_dim, 0.5)
        attn = self.softmax(attn)
        v = k.transpose(1,2)# 1, 1024, 128
        output = torch.matmul(attn,v)# 1, 4096, 128
        output = rearrange(output.transpose(1, 2).contiguous(), '(b h w) c (p1 p2) -> b c (h p1) (w p2)', p1=patch_size[0], p2=patch_size[1], h=h_//patch_size[0], w=w_//patch_size[1])
        return output + x_low

#------------------------------------------------------------------#
# Improved Version of Spatial Dependency Perception Module SDP
# 2025 03 15 szc 
#------------------------------------------------------------------#
class SDP_Improved(BaseModule):
    def __init__(self,
                dim=256,
                inter_dim=None,
                init_cfg=dict(
                    type='Xavier', layer='Conv2d', distribution='uniform')):
        super(SDP_Improved, self).__init__(init_cfg)
        self.inter_dim=inter_dim
        if self.inter_dim == None:
            self.inter_dim = dim
        self.conv_q = nn.Sequential(*[ConvModule(dim, self.inter_dim, 3, padding=1, bias=False), nn.GroupNorm(32,self.inter_dim)])
        self.conv_k = nn.Sequential(*[ConvModule(dim, self.inter_dim, 3, padding=1, bias=False), nn.GroupNorm(32,self.inter_dim)])
        self.conv = nn.Sequential(*[ConvModule(self.inter_dim, dim, 3, padding=1, bias=False), nn.GroupNorm(32, dim)])
        self.softmax = nn.Softmax(dim=-1)
    def forward(self, x_low, x_high, patch_size):
        b_, _, h_, w_ = x_low.size()
        q = rearrange(self.conv_q(x_low), 'b c (h p1) (w p2) -> (b h w) c (p1 p2)', p1=patch_size[0], p2=patch_size[1])
        q = q.transpose(1,2) # 1,4096,128
        k = rearrange(self.conv_k(x_high), 'b c (h p1) (w p2) -> (b h w) c (p1 p2)', p1=patch_size[0], p2=patch_size[1])
        attn = torch.matmul(q, k) # 1, 4096, 1024
        attn = attn / np.power(self.inter_dim, 0.5)
        attn = self.softmax(attn)
        v = k.transpose(1,2)# 1, 1024, 128
        output = torch.matmul(attn,v)# 1, 4096, 128
        output = rearrange(output.transpose(1, 2).contiguous(), '(b h w) c (p1 p2) -> b c (h p1) (w p2)', p1=patch_size[0], p2=patch_size[1], h=h_//patch_size[0], w=w_//patch_size[1])
        output = self.conv(output + x_low)
        return output 


#------------------------------------------------------------------#
# HS_FPN
#------------------------------------------------------------------#
# # @NECKS.register_module()
# class HS_FPN(BaseModule):
#     def __init__(self,
#                 in_channels,
#                 out_channels,
#                 num_outs,
#                 ratio = (0.25, 0.25),
#                 start_level=0,
#                 end_level=-1,
#                 add_extra_convs=False,
#                 relu_before_extra_convs=False,
#                 no_norm_on_lateral=False,
#                 conv_cfg=None,
#                 norm_cfg=None,
#                 act_cfg=None,
#                 upsample_cfg=dict(mode='nearest'),
#                 init_cfg=dict(
#                     type='Xavier', layer='Conv2d', distribution='uniform')):
#         super(HS_FPN, self).__init__(init_cfg)
#         assert isinstance(in_channels, list)
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.num_ins = len(in_channels)
#         self.num_outs = num_outs
#         self.relu_before_extra_convs = relu_before_extra_convs
#         self.no_norm_on_lateral = no_norm_on_lateral
#         self.fp16_enabled = False
#         self.upsample_cfg = upsample_cfg.copy()

#         if end_level == -1 or end_level == self.num_ins - 1:
#             self.backbone_end_level = self.num_ins
#             assert num_outs >= self.num_ins - start_level
#         else:
#             # if end_level is not the last level, no extra level is allowed
#             self.backbone_end_level = end_level + 1
#             assert end_level < self.num_ins
#             assert num_outs == end_level - start_level + 1
#         self.start_level = start_level
#         self.end_level = end_level
#         self.add_extra_convs = add_extra_convs
#         assert isinstance(add_extra_convs, (str, bool))
#         if isinstance(add_extra_convs, str):
#             # Extra_convs_source choices: 'on_input', 'on_lateral', 'on_output'
#             assert add_extra_convs in ('on_input', 'on_lateral', 'on_output')
#         elif add_extra_convs:  # True
#             self.add_extra_convs = 'on_input'

#         self.lateral_convs = nn.ModuleList()
#         self.fpn_convs = nn.ModuleList()

#         for i in range(self.start_level, self.backbone_end_level):
#             l_conv = ConvModule(
#                 in_channels[i],
#                 out_channels,
#                 1,
#                 conv_cfg=conv_cfg,
#                 norm_cfg=norm_cfg if not self.no_norm_on_lateral else None,
#                 act_cfg=act_cfg,
#                 inplace=False)
#             fpn_conv = ConvModule(
#                 out_channels,
#                 out_channels,
#                 3,
#                 padding=1,
#                 conv_cfg=conv_cfg,
#                 norm_cfg=norm_cfg,
#                 act_cfg=act_cfg,
#                 inplace=False)

#             self.lateral_convs.append(l_conv)
#             self.fpn_convs.append(fpn_conv)
#         def interpolate(input):
#             up_mode = 'nearest'
#             return F.interpolate(input, scale_factor=2, mode='nearest', align_corners=False if up_mode == 'bilinear' else None)
#         self.fpn_upsample = interpolate 
#         self.SelfAttn_p4 = HFP(out_channels, ratio=None, isdct=False)
#         self.SelfAttn_p3 = HFP(out_channels, ratio=None, isdct=False)
#         self.SelfAttn_p2 = HFP(out_channels, ratio=ratio, patch=(8, 8), isdct=True)
#         self.SelfAttn_p1 = HFP(out_channels, ratio=ratio, patch=(16, 16), isdct=True)

#         self.CrossAtten_p4_p3 = SDP(dim=out_channels)
#         self.CrossAtten_p3_p2 = SDP(dim=out_channels)
#         self.CrossAtten_p2_p1 = SDP(dim=out_channels)

#         # add extra conv layers (e.g., RetinaNet)
#         extra_levels = num_outs - self.backbone_end_level + self.start_level
#         if self.add_extra_convs and extra_levels >= 1:
#             for i in range(extra_levels):
#                 if i == 0 and self.add_extra_convs == 'on_input':
#                     in_channels = self.in_channels[self.backbone_end_level - 1]
#                 else:
#                     in_channels = out_channels
#                 extra_fpn_conv = ConvModule(
#                     in_channels,
#                     out_channels,
#                     3,
#                     stride=2,
#                     padding=1,
#                     conv_cfg=conv_cfg,
#                     norm_cfg=norm_cfg,
#                     act_cfg=act_cfg,
#                     inplace=False)
#                 self.fpn_convs.append(extra_fpn_conv)

#     @auto_fp16()
#     def forward(self, inputs):
#         """Forward function."""
#         assert len(inputs) == len(self.in_channels)
#         # build laterals
#         laterals = [
#             lateral_conv(inputs[i + self.start_level])
#             for i, lateral_conv in enumerate(self.lateral_convs)
#         ]
#         _, _, h, w = laterals[3].size()
#         laterals[3] = self.SelfAttn_p4(laterals[3])
#         laterals[2] = self.CrossAtten_p4_p3(self.SelfAttn_p3(laterals[2]), self.fpn_upsample(laterals[3]), [h, w])
#         laterals[1] = self.CrossAtten_p3_p2(self.SelfAttn_p2(laterals[1]), self.fpn_upsample(laterals[2]), [h, w])
#         laterals[0] = self.CrossAtten_p2_p1(self.SelfAttn_p1(laterals[0]), self.fpn_upsample(laterals[1]), [h, w])

#         used_backbone_levels = len(laterals)  
        
#         for i in range(used_backbone_levels - 1, 0, -1):
#             # In some cases, fixing `scale factor` (e.g. 2) is preferred, but
#             #  it cannot co-exist with `size` in `F.interpolate`.
#             if 'scale_factor' in self.upsample_cfg:
#                 # fix runtime error of "+=" inplace operation in PyTorch 1.10
#                 laterals[i - 1] = laterals[i - 1] + F.interpolate(
#                     laterals[i], **self.upsample_cfg)
#             else:
#                 prev_shape = laterals[i - 1].shape[2:]
#                 laterals[i - 1] = laterals[i - 1] + F.interpolate(
#                     laterals[i], size=prev_shape, **self.upsample_cfg)
            
#         # # build outputs
#         # part 1: from original levels
#         outs = [
#             self.fpn_convs[i](laterals[i]) for i in range(used_backbone_levels)
#         ]
#         # part 2: add extra levels
#         if self.num_outs > len(outs):
#             # use max pool to get more levels on top of outputs
#             # (e.g., Faster R-CNN, Mask R-CNN)
#             if not self.add_extra_convs:
#                 for i in range(self.num_outs - used_backbone_levels):
#                     outs.append(F.max_pool2d(outs[-1], 1, stride=2))
#             # add conv layers on top of original feature maps (RetinaNet)
#             else:
#                 if self.add_extra_convs == 'on_input':
#                     extra_source = inputs[self.backbone_end_level - 1]
#                 elif self.add_extra_convs == 'on_lateral':
#                     extra_source = laterals[-1]
#                 elif self.add_extra_convs == 'on_output':
#                     extra_source = outs[-1]
#                 else:
#                     raise NotImplementedError
#                 outs.append(self.fpn_convs[used_backbone_levels](extra_source))
#                 for i in range(used_backbone_levels + 1, self.num_outs):
#                     if self.relu_before_extra_convs:
#                         outs.append(self.fpn_convs[i](F.relu(outs[-1])))
#                     else:
#                         outs.append(self.fpn_convs[i](outs[-1]))
#         return tuple(outs) 
    
class SCSAPlug(nn.Module):
	"""
	Standalone, plug-and-play SCSA block (no external framework dependencies).

	Structure matches the paper figure at a high level:
	- Shared Multi-Semantic Spatial Attention (SMSA):
	  1D depthwise convs with multiple receptive fields along H and W.
	- Progressive Channel-wise Self-Attention (PCSA):
	  Downsample -> single/multi-head channel self-attention -> upsample.

	Input/Output: (B, C, H, W) -> (B, C, H, W)

	Args:
		dim: input channels C (must be divisible by 4 for SMSA grouping)
		head_num: number of channel attention heads (>=1)
		window_size: downsample window size used in PCSA
		group_kernel_sizes: four kernel sizes for SMSA [local, small, mid, large]
		down_sample_mode: 'avg' or 'max'
		gate: 'sigmoid' or 'tanh' for SMSA gate
	"""

	def __init__(
		self,
		dim: int,
		head_num: int = 1,
		window_size: int = 7,
		group_kernel_sizes: List[int] = [3, 5, 7, 9],
		down_sample_mode: str = "avg",
		gate: str = "sigmoid",
	):
		super().__init__()
		assert dim % 4 == 0, "dim must be divisible by 4 (for 4-way split in SMSA)."
		assert head_num >= 1 and dim % head_num == 0, "dim must be divisible by head_num."

		self.dim = dim
		self.head_num = head_num
		self.head_dim = dim // head_num
		self.scale = 1.0 / math.sqrt(self.head_dim)
		self.window_size = window_size
		self.down_sample_mode = down_sample_mode

		# --- SMSA (H/W 1D depthwise, multi-kernel, shared by channel groups) ---
		group_ch = dim // 4
		k1, k2, k3, k4 = group_kernel_sizes
		self.dw1_h = nn.Conv1d(group_ch, group_ch, k1, padding=k1 // 2, groups=group_ch)
		self.dw2_h = nn.Conv1d(group_ch, group_ch, k2, padding=k2 // 2, groups=group_ch)
		self.dw3_h = nn.Conv1d(group_ch, group_ch, k3, padding=k3 // 2, groups=group_ch)
		self.dw4_h = nn.Conv1d(group_ch, group_ch, k4, padding=k4 // 2, groups=group_ch)

		self.dw1_w = nn.Conv1d(group_ch, group_ch, k1, padding=k1 // 2, groups=group_ch)
		self.dw2_w = nn.Conv1d(group_ch, group_ch, k2, padding=k2 // 2, groups=group_ch)
		self.dw3_w = nn.Conv1d(group_ch, group_ch, k3, padding=k3 // 2, groups=group_ch)
		self.dw4_w = nn.Conv1d(group_ch, group_ch, k4, padding=k4 // 2, groups=group_ch)

		# GroupNorm with 4 groups as in the figure (n=4)
		self.gn_h = nn.GroupNorm(4, dim)
		self.gn_w = nn.GroupNorm(4, dim)
		self.gate = nn.Sigmoid() if gate == "sigmoid" else nn.Tanh()

		# --- PCSA (channel self-attention) ---
		if down_sample_mode == "avg":
			self.pool = nn.AvgPool2d(kernel_size=window_size, stride=window_size)
		else:
			self.pool = nn.MaxPool2d(kernel_size=window_size, stride=window_size)

		# light projection before attention (optional but stabilizes)
		self.pre = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
		self.norm = nn.GroupNorm(1, dim)

		# q, k, v along channels (1x1 conv keeps spatial)
		self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
		self.k = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
		self.v = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
		self.proj = nn.Conv2d(dim, dim, kernel_size=1, bias=True)

	def _spatial_multi_semantic_attn(self, x: torch.Tensor) -> torch.Tensor:
		b, c, h, w = x.shape
		group_ch = c // 4

		# (B, C, H) and (B, C, W) via GAP along the other axis
		x_h = x.mean(dim=3)  # (B, C, H)
		x_w = x.mean(dim=2)  # (B, C, W)

		lh, gh_s, gh_m, gh_l = torch.split(x_h, group_ch, dim=1)
		lw, gw_s, gw_m, gw_l = torch.split(x_w, group_ch, dim=1)

		# depthwise convs along H and W
		y_h = torch.cat([
			self.dw1_h(lh), self.dw2_h(gh_s), self.dw3_h(gh_m), self.dw4_h(gh_l)
		], dim=1)  # (B, C, H)
		y_w = torch.cat([
			self.dw1_w(lw), self.dw2_w(gw_s), self.dw3_w(gw_m), self.dw4_w(gw_l)
		], dim=1)  # (B, C, W)

		# group norm + gate
		# reshape to (B, C, H, 1) / (B, C, 1, W) so GroupNorm sees channels
		y_h_2d = y_h.view(b, c, h, 1)
		y_w_2d = y_w.view(b, c, 1, w)
		a_h = self.gate(self.gn_h(y_h_2d))
		a_w = self.gate(self.gn_w(y_w_2d))

		return x * a_h * a_w

	def _channel_self_attention(self, x: torch.Tensor) -> torch.Tensor:
		b, c, h, w = x.shape

		y = self.pool(x)  # (B, C, h', w')
		y = self.pre(y)
		y = self.norm(y)

		q = self.q(y)
		k = self.k(y)
		v = self.v(y)

		# reshape to (B, heads, head_dim, N)
		heads = self.head_num
		hdim = self.head_dim
		n_tokens = q.shape[2] * q.shape[3]

		def to_bhcn(t: torch.Tensor) -> torch.Tensor:
			return t.view(b, heads, hdim, n_tokens)

		qh = to_bhcn(q)
		kh = to_bhcn(k)
		vh = to_bhcn(v)

		attn = torch.matmul(qh, kh.transpose(-2, -1)) * self.scale  # (B, heads, hdim, hdim)
		attn = torch.softmax(attn, dim=-1)
		out = torch.matmul(attn, vh)  # (B, heads, hdim, N)

		out = out.view(b, c, q.shape[2], q.shape[3])
		out = self.proj(out)
		# upsample back to original spatial size
		out = F.interpolate(out, size=(h, w), mode="nearest")
		return out

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		# 1) spatial attention
		x_spa = self._spatial_multi_semantic_attn(x)
		# 2) channel self-attention (progressive)
		x_cha = self._channel_self_attention(x_spa)
		# 3) residual refinement
		return x_spa + x_cha


""" # mamba2 备份 ================================
# SS2D m0：针对 mamba2 后端的实现，支持分块（chunked）selective scan
class SS2Dm0:
    def __initm0__(
        self,
        # basic dims ===========
        d_model=96,#输入通道
        d_state=16, # now with mamba2, dstate should be bigger...
        ssm_ratio=2.0,
        dt_rank="auto",
        act_layer=nn.GELU,
        # dwconv ===============
        d_conv=3, # < 2 means no conv 
        conv_bias=True,
        # ======================
        dropout=0.0,
        bias=False,
        # dt init ==============
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        initialize="v2",
        # ======================
        forward_type="m0",
        # ======================
        with_initial_state=False,
        # ======================
        **kwargs,    
    ):
        factory_kwargs = {"device": None, "dtype": None}  # 工厂参数：占位的 device/dtype，实际 device/dtype 在 .to() 时设置
        super().__init__()  # 调用父类初始化（支持多重继承的初始化语义）
        # ensure channel_first attribute exists for forwardm0 which checks it
        self.channel_first = kwargs.get("channel_first", False)
        d_inner = int(ssm_ratio * d_model)  # 内部通道数：SSM 内部使用的中间维度 math.ceil 向上取整
        dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank  # dt_rank 自动计算或使用传入值
        assert d_inner % dt_rank == 0  # 确保 d_inner 可被 dt_rank 整除，否则后续 reshape 会失败
        self.with_dconv = d_conv > 1  # 是否启用深度可分离卷积分支（当 d_conv>1 时启用）
        Linear = nn.Linear  # 局部别名，用于后续按需替换为二维/一维线性
        self.forward = self.forwardm0  # 默认前向方法指向 m0 实现（通过外部配置可替换）

    
        # tags for forward_type ==============================
        checkpostfix = SS2Dv2.checkpostfix  # 获取用于解析 forward_type 后缀的工具函数
        self.disable_force32, forward_type = checkpostfix("_no32", forward_type)  # 如果标记 _no32 则禁用强制 fp32
        self.oact, forward_type = checkpostfix("_oact", forward_type)  # 如果标记 _oact 则在输出使用激活
        self.disable_z, forward_type = checkpostfix("_noz", forward_type)  # 如果标记 _noz 则禁用调制分支 z
        self.disable_z_act, forward_type = checkpostfix("_nozact", forward_type)  # 如果标记 _nozact 则禁用 z 的激活
        self.out_norm, forward_type = SS2Dv2.get_outnorm(forward_type, d_inner, False)  # 根据 forward_type 获取输出归一化层

        # forward_type debug =======================================
        FORWARD_TYPES = dict(
            m0=partial(self.forward_corem0, force_fp32=True, dstate=d_state),  # 将 forward_type m0 映射到具体核心实现 先尝试turefp32
        )
        self.forward_core = FORWARD_TYPES.get(forward_type, None)  # 根据 forward_type 获取对应的 core 方法
        k_group = 4  # 分组数量（通常为 4），用于分块并行计算/参数分配

        # in proj =======================================
        d_proj = d_inner if self.disable_z else (d_inner * 2)  # 投影输出维度：如果有 z，则需要两倍维度（主分量 + 调制分量）
        self.in_proj = Linear(d_model, d_proj, bias=bias)  # 输入投影层，把输入通道投影到内部通道维度
        self.act: nn.Module = act_layer()  # 非线性激活（如 GELU）实例，用于各处激活
        
        # conv =======================================
        if self.with_dconv:  # 如果启用了深度卷积，则构建 depthwise conv2d（channel_last 输入/输出）
            self.conv2d = nn.Sequential(
                Permute(0, 3, 1, 2),  # 将 (B, H, W, C) -> (B, C, H, W)
                nn.Conv2d(
                    in_channels=d_inner,  # 深度可分离卷积输入通道数
                    out_channels=d_inner,  # 输出通道数等于输入（depthwise）
                    groups=d_inner,  # groups=d_inner 表示 depthwise
                    bias=conv_bias,  # 是否有偏置
                    kernel_size=d_conv,  # 卷积核大小
                    padding=(d_conv - 1) // 2,  # 保持尺寸的 padding
                    **factory_kwargs,  # 占位的 device/dtype（随后会被 .to() 覆盖）
                ),
                Permute(0, 2, 3, 1),  # 将 (B, C, H, W) -> (B, H, W, C)
            ) 
        
        # x proj ============================
        self.x_proj = [
            nn.Linear(d_inner, (dt_rank + d_state * 2), bias=False)  # 每组的线性映射，用于将输入映射到 dt + Bs + Cs 的组合维度
            for _ in range(k_group)
        ]
        # 将每个线性层的权重堆叠成一个参数张量，便于在 forward 时用 einsum/批量计算
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))  # (K, N, inner)
        del self.x_proj  # 已经提取权重参数，删除临时列表以节省内存
        
        # out proj =======================================
        self.out_act = nn.GELU() if self.oact else nn.Identity()  # 输出激活（可选）
        self.out_proj = Linear(d_inner, d_model, bias=bias)  # 输出投影，将内部通道恢复到模型期望通道
        self.dropout = nn.Dropout(dropout) if dropout > 0. else nn.Identity()  # 输出 dropout（可配置）

        if initialize in ["v1"]:  # 初始化策略 v1：随机 A_logs，Ds 全 1，dt_projs_bias 小范围随机
            self.Ds = nn.Parameter(torch.ones((k_group, dt_rank, int(d_inner // dt_rank))))  # D 标量（或因子）
            self.A_logs = nn.Parameter(torch.randn((k_group, dt_rank)))  # A 的对数或参数化形式，后续取负指数得到稳定项
            self.dt_projs_bias = nn.Parameter(0.1 * torch.randn((k_group, dt_rank)))  # dt 投影的偏置项
        elif initialize in ["v2"]:  # 初始化策略 v2：A_logs 置零，Ds 全 1，dt_projs_bias 使用小正随机
            self.Ds = nn.Parameter(torch.ones((k_group, dt_rank, int(d_inner // dt_rank))))
            self.A_logs = nn.Parameter(torch.zeros((k_group, dt_rank)))  # 更保守的 A 初始化
            self.dt_projs_bias = nn.Parameter(0.1 * torch.rand((k_group, dt_rank)))

        # init state ============================
        self.initial_state = None  # 可能的初始隐状态（可选），用于维持跨批次或序列的状态
        if with_initial_state:
            # 如果需要初始状态，则创建不可训练的参数来保存初始状态模板
            self.initial_state = nn.Parameter(torch.zeros((1, k_group * dt_rank, int(d_inner // dt_rank), d_state)), requires_grad=False)

    def forward_corem0(
        self,
        x: torch.Tensor=None, 
        # ==============================
        force_fp32=True, #False : input fp32 使用false 有nan风险，尤其是当dstate较大时；True: 强制使用fp32计算以提高数值稳定性，适用于大dstate
        chunk_size = 64,
        dstate = 64,        
        # ==============================
        selective_scan_backend = None,
        scan_mode = "cross2d",
        scan_force_torch = False,
        # ==============================
        **kwargs,
    ):
        assert scan_mode in ["unidi", "bidi", "cross2d"]  # 支持的扫描模式校验
        assert selective_scan_backend in [None, "triton", "torch"]  # 可选后端：triton 或 torch
        # 强制从输入开始全程 fp32（含 einsum）
        force_fp32 = True
        x = x.to(torch.float32)
        x_proj_weight = self.x_proj_weight.to(torch.float32)
        x_proj_bias = getattr(self, "x_proj_bias", None)  # 可选的 x_proj 偏置参数
        to_fp32 = lambda *args: (_a.to(torch.float32) for _a in args)  # 辅助函数：将张量转换为 fp32

        N = dstate  # 隐状态维度名（局部别名）
        B, H, W, RD = x.shape  # 输入形状：batch, height, width, raw_dim（合并的通道信息）
        K, R = self.A_logs.shape  # A_logs 的形状：分组数 K, 每组 rank R
        K, R, D = self.Ds.shape  # Ds 的形状：K, R, D（D 是分块深度）
        assert RD == R * D  # 校验投影拆分一致性
        L = H * W  # 平面序列长度
        KR = K * R  # K * R 的组合大小
        _scan_mode = dict(cross2d=0, unidi=1, bidi=2, cascade2d=3)[scan_mode]  # 将字符串模式映射到内部整数编码

        initial_state = None
        if self.initial_state is not None:
            # 如果存在保存的初始状态，则根据 batch 复制一份作为当前批次的 initial_state
            assert self.initial_state.shape[-1] == dstate
            initial_state = self.initial_state.detach().repeat(B, 1, 1, 1)
        # 将 (B, H, W, RD) 通过 cross_scan_fn 重排为扫描友好的布局 (B, H, W, 4, D)，把空间位置展平为序列并按 group方便按扫描顺序处理
        xs = cross_scan_fn(x.view(B, H, W, RD), in_channel_first=False, out_channel_first=False, scans=_scan_mode, force_torch=scan_force_torch)  #返回张量的标准化形状为 (B, L, K, D)
        # 使用 einsum 将 xs 与预先堆叠的投影权重相乘，得到每组的投影结果 b l k c 返回 kernel 写好的重排/展开结果
        x_dbl = torch.einsum("b l k d, k c d -> b l k c", xs, x_proj_weight)
        #对索引 d 做点积累加，计算每个 batch b、每个位置 l、每个扫描组 k 的 C 维投影：x_dbl[b,l,k,c] = sum_d xs[b,l,k,d] * x_proj_weight[k,c,d]
        # #结果形状为 (B, L, K, C)。
        if x_proj_bias is not None:
            # 可选偏置调整
            x_dbl = x_dbl + x_proj_bias.view(1, -1, K, 1)
        # 将投影结果拆分为 dts (时间/步长投影)，Bs 和 Cs（SSM 的 B/C 系数）
        dts, Bs, Cs = torch.split(x_dbl, [R, N, N], dim=3)#在最后一个维度上拆分成三部分，分别是 R、N、N 大小的块，得到 dts、Bs、Cs 三个张量
        # 变形以便后续直接用于 selective scan 的输入格式
        xs = xs.contiguous().view(B, L, KR, D)#张量重塑
        dts = dts.contiguous().view(B, L, KR)
        Bs = Bs.contiguous().view(B, L, K, N)
        Cs = Cs.contiguous().view(B, L, K, N)
        if force_fp32:
            xs, dts, Bs, Cs = to_fp32(xs, dts, Bs, Cs)  # 根据需要转换为 fp32 以提高数值稳定性

        As = -self.A_logs.to(torch.float).exp().view(KR)  # 通过对 A_logs 取负指数得到稳定的 A 系数（0<exp(A*dt)<1）
        Ds = self.Ds.to(torch.float).view(KR, D)  # D 参数，用于 selective scan 的缩放/投影
        dt_bias = self.dt_projs_bias.view(KR)  # dt 投影的偏置，展平为 KR 维度

        if force_fp32:
            xs, dts, Bs, Cs = to_fp32(xs, dts, Bs, Cs)  # 再次根据需要转换为 fp32

        # 调用分块（chunked） selective scan 实现，返回 ys（按块计算的输出）与 final_state（可选返回）
        ys, final_state = selective_scan_chunk_fn(
            xs, dts, As, Bs, Cs, chunk_size=chunk_size, D=Ds, dt_bias=dt_bias,
            initial_states=initial_state, dt_softplus=True, return_final_states=True,
            backend=selective_scan_backend,
        )
        # 将 ys 重新合并回空间布局并恢复到 (B, H, W, C) 格式
        y: torch.Tensor = cross_merge_fn(ys.view(B, H, W, K, RD), in_channel_first=False, out_channel_first=False, scans=_scan_mode, force_torch=scan_force_torch)

        if getattr(self, "__DEBUG__", False):
            # 调试信息保存到 __data__，便于后续分析中间张量
            setattr(self, "__data__", dict(
                A_logs=self.A_logs, Bs=Bs, Cs=Cs, Ds=self.Ds,
                us=xs, dts=dts, delta_bias=self.dt_projs_bias,
                initial_state=self.initial_state, final_satte=final_state,
                ys=ys, y=y, H=H, W=W,
            ))
        if self.initial_state is not None:
            # 如果启用了 initial_state，则用本次计算得到的 final_state 聚合并保存，作为下一次调用的初始状态模板
            self.initial_state = nn.Parameter(final_state.detach().sum(0, keepdim=True), requires_grad=False)

        y = self.out_norm(y.view(B, H, W, -1))  # 对输出进行归一化（LayerNorm / BatchNorm 等）并恢复最后的 channel 维度

        return y.to(x.dtype)  # 返回与输入相同数据类型的输出
    def forwardm0(self, x: torch.Tensor, **kwargs):
            x = self.in_proj(x)  # 输入投影，将输入通道映射到内部维度
            if not self.disable_z:  # 如果启用了 z 调制分支，则拆分为主分量 x 和调制分量 z
                x, z = x.chunk(2, dim=(1 if self.channel_first else -1))  # 在通道维度切分 把张量拆成 2 份
                if not self.disable_z_act:
                    z = self.act(z)  # 对调制分量进行激活（可选）
            if self.with_dconv:
                x = self.conv2d(x)  # 可选的 depthwise conv（作用于主分量 x）
            x = self.act(x)  # 主分量激活
            y = self.forward_core(x)  # 调用 core 计算（如 selective scan 块）得到 y
            y = self.out_act(y)  # 可选的输出激活
            if not self.disable_z:
                y = y * z  # 用调制分量 z 对输出进行逐元素调制
            out = self.dropout(self.out_proj(y))  # 输出投影 + dropout
            return out
 """