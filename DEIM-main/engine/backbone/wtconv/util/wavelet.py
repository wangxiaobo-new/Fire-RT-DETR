import pywt
import torch
import torch.nn.functional as F


def create_2d_wavelet_filter(wave, in_size, out_size, type=torch.float):
    """
    使用 PyWavelets 为给定的一维小波名创建可分离的二维分析（分解）和合成（重构）滤波器。

    参数：
        wave (str)：小波名称（例如 'db1'、'haar'）。
        in_size (int)：输入通道数，用于把分解滤波器按通道复制。
        out_size (int)：输出通道数，用于把重构滤波器按通道复制。
        type (torch.dtype)：返回张量的数据类型。

    返回：
        dec_filters (Tensor)：分解滤波器，初始形状为 (4, Kh, Kw)，随后通过 repeat
            扩展为每个输入通道一组滤波器，顺序为 [LL, LH, HL, HH]。
        rec_filters (Tensor)：重构滤波器，形状和用途与 dec_filters 类似，供 conv_transpose 使用。

    说明：
        - 通过将 1D 的低通/高通滤波器外积得到 2D 可分离滤波器。
        - 调用方通常以分组卷积（groups == 通道数）的方式使用这些滤波器（参见 wavelet_2d_transform）。
    """
    w = pywt.Wavelet(wave)

    # PyWavelets provides 1D decomposition filters dec_lo/dec_hi (low/high pass)
    # For convolution-based decomposition we reverse the coefficients (filter flip).
    # PyWavelets 提供的一维分解滤波器 dec_lo/dec_hi，卷积实现中需翻转系数
    dec_hi = torch.tensor(w.dec_hi[::-1], dtype=type)
    dec_lo = torch.tensor(w.dec_lo[::-1], dtype=type)

    # Build 2D separable filters by outer products: low*low, low*high, high*low, high*high
    # 通过外积构造 2D 可分离滤波器：LL、LH、HL、HH
    dec_filters = torch.stack([
        dec_lo.unsqueeze(0) * dec_lo.unsqueeze(1),
        dec_lo.unsqueeze(0) * dec_hi.unsqueeze(1),
        dec_hi.unsqueeze(0) * dec_lo.unsqueeze(1),
        dec_hi.unsqueeze(0) * dec_hi.unsqueeze(1),
    ], dim=0)

    # For grouped conv usage we need shape (out_channels, in_channels_per_group, Kh, Kw).
    # Here repeat to create one set of 4 filters per input channel (groups usage later).
    # 扩展为每个输入通道各一组 4 个子带的滤波器，方便与 groups=c 的分组卷积配合使用
    dec_filters = dec_filters[:, None].repeat(in_size, 1, 1, 1)

    # Reconstruction (synthesis) filters use rec_lo/rec_hi (no flip necessary for transpose)
    # 重构（合成）滤波器使用 rec_lo/rec_hi，转置卷积不需要翻转系数
    rec_hi = torch.tensor(w.rec_hi, dtype=type)
    rec_lo = torch.tensor(w.rec_lo, dtype=type)
    rec_filters = torch.stack([
        rec_lo.unsqueeze(0) * rec_lo.unsqueeze(1),
        rec_lo.unsqueeze(0) * rec_hi.unsqueeze(1),
        rec_hi.unsqueeze(0) * rec_lo.unsqueeze(1),
        rec_hi.unsqueeze(0) * rec_hi.unsqueeze(1),
    ], dim=0)

    rec_filters = rec_filters[:, None].repeat(out_size, 1, 1, 1)

    return dec_filters, rec_filters


def wavelet_1d_transform(x, filters):
    """
    通过分组 conv1d 实现一维小波分解。

    参数：
        x (Tensor)：输入形状 (B, C, L)
        filters (Tensor)：卷积核，按需要复制后用于分组卷积。

    返回：
        张量形状为 (B, C, 2, L//2)，第二维为每个通道的子带数（例如低、高子带）。

    实现说明：
        - 使用 groups=C 的分组 conv1d，使每个输入通道独立卷积。
        - `stride=2` 实现下采样 2 倍。
        - Padding 选择使常见对称滤波器得到期望的下采样长度。
    """
    b, c, l = x.shape
    pad = (filters.shape[2] // 2 - 1)
    # 分组卷积：groups==c，每个通道独立滤波，输出通道为 subbands*c
    x = F.conv1d(x, filters, stride=2, groups=c, padding=pad)
    # 重整形为 (B, C, subbands, L//2)
    x = x.reshape(b, c, 2, l // 2)
    return x


def inverse_1d_wavelet_transform(x, filters):
    """
    使用分组 conv_transpose1d 实现一维小波逆变换。

    参数：
        x (Tensor)：输入形状为 (B, C, 2, L_half)，表示每个通道的子带。
        filters (Tensor)：重构滤波器，供 conv_transpose1d 使用。

    返回：
        重建后的信号，形状为 (B, C, L)
    """
    b, c, _, l_half = x.shape
    pad = (filters.shape[2] // 2 - 1)
    # 将子带合并回通道维以用于分组反卷积
    x = x.reshape(b, c * 2, l_half)
    x = F.conv_transpose1d(x, filters, stride=2, groups=c, padding=pad)
    return x


def wavelet_2d_transform(x, filters):
    """
    通过分组 conv2d 实现二维小波分解。

    参数：
        x (Tensor)：形状为 (B, C, H, W)
        filters (Tensor)：核张量，排列使得分组卷积产生 4*C 个输出通道

    返回：
        张量形状为 (B, C, 4, H//2, W//2)，4 个通道分别对应每个输入通道的 LL、LH、HL、HH 子带。

    说明：
        - 使用 groups=c 确保每个输入通道独立处理。
        - stride=2 对空间维度进行下采样。
        - padding 根据滤波器尺寸计算以保证滤波器中心对齐。
    """
    b, c, h, w = x.shape
    pad = (filters.shape[2] // 2 - 1, filters.shape[3] // 2 - 1)
    # 分组 conv2d 将产生 (B, 4*c, H//2, W//2)
    x = F.conv2d(x, filters, stride=2, groups=c, padding=pad)
    # 重整形为 (B, C, 4, H//2, W//2)
    x = x.reshape(b, c, 4, h // 2, w // 2)
    return x


def inverse_2d_wavelet_transform(x, filters):
    """
    通过分组 conv_transpose2d 实现二维小波逆变换。

    参数：
        x (Tensor)：形状为 (B, C, 4, H_half, W_half)
        filters (Tensor)：用于 conv_transpose2d 的重构滤波器。

    返回：
        重建后的张量，形状为 (B, C, H, W)
    """
    b, c, _, h_half, w_half = x.shape
    pad = (filters.shape[2] // 2 - 1, filters.shape[3] // 2 - 1)
    # 将子带合并到通道维以用于分组反卷积: (B, 4*c, H_half, W_half)
    x = x.reshape(b, c * 4, h_half, w_half)
    x = F.conv_transpose2d(x, filters, stride=2, groups=c, padding=pad)
    return x
