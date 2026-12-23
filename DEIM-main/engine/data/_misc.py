"""
Copied from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

# 模块说明：
# - 处理与 torchvision 数据点 / tv_tensors 兼容性的 shim，以及把普通 tensor 转换为 torchvision 的
#   BoundingBoxes/Mask 等 TV_Tensor 类型的辅助函数。
# - 根据不同的 torchvision 版本，导入对应的类型与工具，并设置内部使用的 `_boxes_keys` 以适配
#   不同版本中 BoundingBoxes 构造参数的命名差异（例如 'spatial_size' vs 'canvas_size'）。

import importlib.metadata
from torch import Tensor

if '0.15.2' in importlib.metadata.version('torchvision'):
    import torchvision
    torchvision.disable_beta_transforms_warning()

    from torchvision.datapoints import BoundingBox as BoundingBoxes
    from torchvision.datapoints import BoundingBoxFormat, Mask, Image, Video
    from torchvision.transforms.v2 import SanitizeBoundingBox as SanitizeBoundingBoxes
    _boxes_keys = ['format', 'spatial_size']

elif '0.17' > importlib.metadata.version('torchvision') >= '0.16':
    import torchvision
    torchvision.disable_beta_transforms_warning()

    from torchvision.transforms.v2 import SanitizeBoundingBoxes
    from torchvision.tv_tensors import (
        BoundingBoxes, BoundingBoxFormat, Mask, Image, Video)
    _boxes_keys = ['format', 'canvas_size']

elif importlib.metadata.version('torchvision') >= '0.17':
    import torchvision
    from torchvision.transforms.v2 import SanitizeBoundingBoxes
    from torchvision.tv_tensors import (
        BoundingBoxes, BoundingBoxFormat, Mask, Image, Video)
    _boxes_keys = ['format', 'canvas_size']

else:
    raise RuntimeError('Please make sure torchvision version >= 0.15.2')



def convert_to_tv_tensor(tensor: Tensor, key: str, box_format='xyxy', spatial_size=None) -> Tensor:
    """
    Args:
        tensor (Tensor): input tensor
        key (str): transform to key

    Return:
        Dict[str, TV_Tensor]
    """
    # 简要：将原始的 boxes/masks Tensor 包装为 torchvision 的 TV_Tensor 类型（BoundingBoxes 或 Mask），
    #       便于后续使用 torchvision.transforms.v2 的变换与操作。
    # 参数说明：
    # - tensor: 原始 tensor（例如 boxes 的形状通常为 [N,4]），
    # - key: 指定转换的目标类型，当前仅支持 'boxes' 或 'masks'，
    # - box_format: boxes 的格式字符串，如 'xyxy' 或 'xywh'，将被映射为 `BoundingBoxFormat` 枚举，
    # - spatial_size: 在创建 BoundingBoxes 时需要指定画布/空间尺寸，用于某些版本的 torchvision。

    assert key in ('boxes', 'masks', ), "Only support 'boxes' and 'masks'"

    if key == 'boxes':
        # 将 box_format 转为 BoundingBoxFormat 枚举，并根据当前 torchvision 版本所需的关键字参数构建 BoundingBoxes
        box_format = getattr(BoundingBoxFormat, box_format.upper())
        _kwargs = dict(zip(_boxes_keys, [box_format, spatial_size]))
        return BoundingBoxes(tensor, **_kwargs)

    if key == 'masks':
        # 直接用 Mask 包装 masks Tensor
       return Mask(tensor)
