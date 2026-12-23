"""
Copied from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

# 模块说明：封装并注册常用的数据增强/变换算子，
# 便于在数据管道中通过名称从 `GLOBAL_CONFIG` 动态构造使用。
# 包含：图像/框转换、Padding、随机裁剪（IoU-based）、像素级变换、以及一些工具封装（EmptyTransform、PadToSize 等）。

import torch
import torch.nn as nn

import torchvision
import torchvision.transforms.v2 as T
import torchvision.transforms.v2.functional as F

import PIL
import PIL.Image

from typing import Any, Dict, List, Optional

from .._misc import convert_to_tv_tensor, _boxes_keys
from .._misc import Image, Video, Mask, BoundingBoxes
from .._misc import SanitizeBoundingBoxes

from ...core import register
torchvision.disable_beta_transforms_warning()


RandomPhotometricDistort = register()(T.RandomPhotometricDistort)
RandomZoomOut = register()(T.RandomZoomOut)
RandomHorizontalFlip = register()(T.RandomHorizontalFlip)
Resize = register()(T.Resize)
# ToImageTensor = register()(T.ToImageTensor)
# ConvertDtype = register()(T.ConvertDtype)
# PILToTensor = register()(T.PILToTensor)
SanitizeBoundingBoxes = register(name='SanitizeBoundingBoxes')(SanitizeBoundingBoxes)
RandomCrop = register()(T.RandomCrop)
Normalize = register()(T.Normalize)

# 说明：上面一组语句通过 `register()` 将 torchvision 的若干 transform 或本地工具函数
# 注册到框架的全局 registry 中，便于在配置中以字符串名称引用并实例化。


@register()
class EmptyTransform(T.Transform):
    def __init__(self, ) -> None:
        super().__init__()

    # 类 `EmptyTransform`：占位变换，不修改输入。
    # 用途：在无需变换时作为默认占位，保持数据流水线接口一致。
    def forward(self, *inputs):
        inputs = inputs if len(inputs) > 1 else inputs[0]
        return inputs

    def transform(self, inpt, params):
        # torchvision v2 expects a `transform(inpt, params)` method on transforms.
        # For EmptyTransform this is a no-op and simply returns the input unchanged.
        return inpt


@register()
class PadToSize(T.Pad):
    _transformed_types = (
        PIL.Image.Image,
        Image,
        Video,
        Mask,
        BoundingBoxes,
    )
    def _get_params(self, flat_inputs: List[Any]) -> Dict[str, Any]:
        sp = F.get_spatial_size(flat_inputs[0])
        h, w = self.size[1] - sp[0], self.size[0] - sp[1]
        self.padding = [0, 0, w, h]
        return dict(padding=self.padding)

    def __init__(self, size, fill=0, padding_mode='constant') -> None:
        if isinstance(size, int):
            size = (size, size)
        self.size = size
        super().__init__(0, fill, padding_mode)

    def _transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        fill = self._fill[type(inpt)]
        padding = params['padding']
        return F.pad(inpt, padding=padding, fill=fill, padding_mode=self.padding_mode)  # type: ignore[arg-type]

    def __call__(self, *inputs: Any) -> Any:
        outputs = super().forward(*inputs)
        if len(outputs) > 1 and isinstance(outputs[1], dict):
            outputs[1]['padding'] = torch.tensor(self.padding)
        return outputs

    def transform(self, inpt, params):
        # Delegate to _transform so torchvision v2 Transform pipelines can call transform(inpt, params)
        return self._transform(inpt, params)

    # 类 `PadToSize`：扩展的 Pad 操作，用于将输入 pad 到指定大小并记录 padding 信息（写入返回的 meta dict）。
    # 适用场景：在需要对多模态输入（图像 + bounding boxes + mask）同步 padding 时使用。


@register()
class RandomIoUCrop(T.RandomIoUCrop):
    def __init__(self, min_scale: float = 0.3, max_scale: float = 1, min_aspect_ratio: float = 0.5, max_aspect_ratio: float = 2, sampler_options: Optional[List[float]] = None, trials: int = 40, p: float = 1.0):
        super().__init__(min_scale, max_scale, min_aspect_ratio, max_aspect_ratio, sampler_options, trials)
        self.p = p

    def __call__(self, *inputs: Any) -> Any:
        if torch.rand(1) >= self.p:
            return inputs if len(inputs) > 1 else inputs[0]

        # 类 `RandomIoUCrop`：基于 IoU 的随机裁剪（包装 torchvision 的实现），
        # 增加了概率参数 `p` 控制是否应用该变换（p < 1 时按概率跳过）。
        return super().forward(*inputs)


@register()
class ConvertBoxes(T.Transform):
    _transformed_types = (
        BoundingBoxes,
    )
    def __init__(self, fmt='', normalize=False) -> None:
        super().__init__()
        self.fmt = fmt
        self.normalize = normalize

    def _transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        spatial_size = getattr(inpt, _boxes_keys[1])
        if self.fmt:
            in_fmt = inpt.format.value.lower()
            inpt = torchvision.ops.box_convert(inpt, in_fmt=in_fmt, out_fmt=self.fmt.lower())
            inpt = convert_to_tv_tensor(inpt, key='boxes', box_format=self.fmt.upper(), spatial_size=spatial_size)

        if self.normalize:
            inpt = inpt / torch.tensor(spatial_size[::-1]).tile(2)[None]

        return inpt

    def transform(self, inpt, params):
        return self._transform(inpt, params)

    # 类 `ConvertBoxes`：用于将 bounding boxes 在不同格式间转换（例如 xyxy <-> xywh），
    # 并可选择将坐标归一化到 [0,1]（normalize=True）。适配不同模型/库的框格式要求。


@register()
class ConvertPILImage(T.Transform):
    _transformed_types = (
        PIL.Image.Image,
    )
    def __init__(self, dtype='float32', scale=True) -> None:
        super().__init__()#传入父类的初始化方法
        self.dtype = dtype
        self.scale = scale

    def _transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        inpt = F.pil_to_tensor(inpt)
        if self.dtype == 'float32':
            inpt = inpt.float()

        if self.scale:
            inpt = inpt / 255.

        inpt = Image(inpt)

        return inpt

    def transform(self, inpt, params):
        return self._transform(inpt, params)

    # 类 `ConvertPILImage`：将 PIL.Image 转为内部使用的 `Image`（tensor）表示，
    # 支持 dtype 转换与像素归一化（除以 255）。常用于从 PIL 图像源构建训练输入。
@register()
class ConvertPILImageNoScale(T.Transform):
    _transformed_types = (
        PIL.Image.Image,
    )
    def __init__(self, dtype='float32', scale=False, mean: Optional[list]=None, std: Optional[list]=None, normalize: bool=False) -> None:
        super().__init__()
        self.dtype = dtype
        self.scale = scale
        self.normalize = normalize
        # mean/std are expected in image value scale matching `scale` setting (e.g. 0-255 if scale=False)
        self._mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1) if mean is not None else None
        self._std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1) if std is not None else None

    def _transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        inpt = F.pil_to_tensor(inpt)
        if self.dtype == 'float32':
            inpt = inpt.float()

        if self.scale:
            inpt = inpt / 255.

        if self.normalize:
            if self._mean is None or self._std is None:
                raise ValueError('ConvertPILImageNoScale: normalize=True but mean/std not provided')
            mean = self._mean.to(dtype=inpt.dtype, device=inpt.device)
            std = self._std.to(dtype=inpt.dtype, device=inpt.device)
            inpt = (inpt - mean) / std

        inpt = Image(inpt)

        return inpt

    def transform(self, inpt, params):
        return self._transform(inpt, params)

    # 类 `ConvertPILImageNoScale`：与 `ConvertPILImage` 基本相同，但默认不进行像素除以 255 的归一化（scale=False）。
    # 适用于希望在后续由 `DetDataPreprocessor` 统一完成归一化的配置场景。
