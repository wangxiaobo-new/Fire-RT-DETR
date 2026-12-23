import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    # normal package import (works when imported as a package)
    from .util import wavelet
except Exception:
    # fallback: load the neighbouring util/wavelet.py by path so the file
    # can also be executed as a script (avoids "relative import" errors).
    import importlib.util, pathlib, sys
    _path = pathlib.Path(__file__).resolve().parent / "util" / "wavelet.py"
    _spec = importlib.util.spec_from_file_location("wavelet", str(_path))
    wavelet = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(wavelet)


class WTConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, bias=True, wt_levels=1, wt_type='db1'): #kernel_size=3
        super(WTConv2d, self).__init__()
#wt_levels：小波分解层数（逐层对低频再做小波分解）。
#wt_type：小波类型（如 'haar'、'db1'）。
        assert in_channels == out_channels
        self.in_channels = in_channels
        self.wt_levels = wt_levels
        self.stride = stride
        self.dilation = 1

        # 先以局部变量接收生成的核，之后用 register_buffer 注册为 module 的 buffer
        wt_filter, iwt_filter = wavelet.create_2d_wavelet_filter(wt_type, in_channels, in_channels, torch.float) # 生成核函数
        # self.wt_filter = nn.Parameter(self.wt_filter, requires_grad=False)
        # self.iwt_filter = nn.Parameter(self.iwt_filter, requires_grad=False)
#变为非参数的 buffer 优化器不会遍历/存储它们
        # register the buffers on the module (this will set self.wt_filter / self.iwt_filter)
        # guard against repeated registration (can occur in some dynamic import/reload scenarios)
        if not hasattr(self, 'wt_filter'):
            self.register_buffer('wt_filter', wt_filter)
        if not hasattr(self, 'iwt_filter'):
            self.register_buffer('iwt_filter', iwt_filter)
        # 用两层 3x3 depthwise 卷积替代单层大核（无激活），以接近 5x5 感受野但参数更少
        self.base_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding='same', stride=1, dilation=1, groups=in_channels, bias=bias),
            nn.Conv2d(in_channels, in_channels, 3, padding='same', stride=1, dilation=1, groups=in_channels, bias=bias),
        )
        self.base_scale = _ScaleModule([1,in_channels,1,1]) #每层的可学习缩放

        # 每一层小波子带卷积也改为两层 3x3 depthwise 串联（无中间激活）
        self.wavelet_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels*4, in_channels*4, 3, padding='same', stride=1, dilation=1, groups=in_channels*4, bias=False),
                    nn.Conv2d(in_channels*4, in_channels*4, 3, padding='same', stride=1, dilation=1, groups=in_channels*4, bias=False),
                ) for _ in range(self.wt_levels)
            ]
        )
        self.wavelet_scale = nn.ModuleList(
            [_ScaleModule([1,in_channels*4,1,1], init_scale=0.1) for _ in range(self.wt_levels)]
        )

        if self.stride > 1:
            self.do_stride = nn.AvgPool2d(kernel_size=1, stride=stride)
        else:
            self.do_stride = None

    def forward(self, x):

        x_ll_in_levels = []
        x_h_in_levels = []
        shapes_in_levels = []

        curr_x_ll = x

        for i in range(self.wt_levels):
            curr_shape = curr_x_ll.shape
            shapes_in_levels.append(curr_shape)
            if (curr_shape[2] % 2 > 0) or (curr_shape[3] % 2 > 0):#补边
                curr_pads = (0, curr_shape[3] % 2, 0, curr_shape[2] % 2) 
                #对应 pad=(left,right,top,bottom)。补偶数以保证能被 2 整除
                curr_x_ll = F.pad(curr_x_ll, curr_pads)

            curr_x = wavelet.wavelet_2d_transform(curr_x_ll, self.wt_filter)
            #形状 (B, C, 4, H2, W2)，其中 4 对应子带 [LL, LH, HL, HH]，H2 = H//2, W2 = W//2。
            curr_x_ll = curr_x[:,:,0,:,:]  # 取低频分量作下一层输入
            #后面用于 reshape 与恢复
            shape_x = curr_x.shape
            #为对四子带进行卷积处理，先 reshape
            curr_x_tag = curr_x.reshape(shape_x[0], shape_x[1] * 4, shape_x[3], shape_x[4])
            #把四个子带并在通道维拼接，变为 (B, C*4, H2, W2)，
            # 以便用单个 Conv2d（self.wavelet_convs[i]）在 depthwise 模式下处理所有子带通道
            curr_x_tag = self.wavelet_scale[i](self.wavelet_convs[i](curr_x_tag))
            #对拼接后的子带做卷积（groups=C*4，即每个通道独立）
            #并乘以可学习缩放（初始较小，init_scale=0.1），控制小波支路初期影响。
            curr_x_tag = curr_x_tag.reshape(shape_x)
            #reshape 回 (B, C, 4, H2, W2)
            #保存处理后低/高频分量
            x_ll_in_levels.append(curr_x_tag[:,:,0,:,:])
            x_h_in_levels.append(curr_x_tag[:,:,1:4,:,:])
        #重建（从最深层向上）
        next_x_ll = None

        for i in range(self.wt_levels-1, -1, -1):
            curr_x_ll = x_ll_in_levels.pop()
            curr_x_h = x_h_in_levels.pop()
            curr_shape = shapes_in_levels.pop() #记录的该层原始输入 shape

            # 初始化 next_x_ll 为与 curr_x_ll 同 shape/device/dtype 的零张量（首次使用时）
            if next_x_ll is None:
                next_x_ll = torch.zeros_like(curr_x_ll)

            curr_x_ll = curr_x_ll + next_x_ll  #跨层残差

            curr_x = torch.cat([curr_x_ll.unsqueeze(2), curr_x_h], dim=2)
            #把低频扩维并与高频沿子带维拼接，得到 (B, C, 4, Hk, Wk)。
            next_x_ll = wavelet.inverse_2d_wavelet_transform(curr_x, self.iwt_filter)

            next_x_ll = next_x_ll[:, :, :curr_shape[2], :curr_shape[3]]

        x_tag = next_x_ll
        assert len(x_ll_in_levels) == 0

        x = self.base_scale(self.base_conv(x))
        # 如果小波分支在某些情况下返回 None（例如未生成重建结果），
        # 使用与主分支相同形状的零张量替代，避免 NoneType 相加报错。
        if x_tag is None:
            x_tag = torch.zeros_like(x)
        x = x + x_tag
        
        if self.do_stride is not None:
            x = self.do_stride(x)

        return x

class _ScaleModule(nn.Module):
    def __init__(self, dims, init_scale=1.0, init_bias=0):
        super(_ScaleModule, self).__init__()
        self.dims = dims
        self.weight = nn.Parameter(torch.ones(*dims) * init_scale)
        self.bias = None
    
    def forward(self, x):
        return torch.mul(self.weight, x)



def __main__():
    #简单测试
    x = torch.randn(3, 8, 32, 32)
    wtconv = WTConv2d(8, 8, kernel_size=3, stride=2, wt_levels=2, wt_type='haar')
    y = wtconv(x)
    print(y.shape)


if __name__ == '__main__':
    __main__()