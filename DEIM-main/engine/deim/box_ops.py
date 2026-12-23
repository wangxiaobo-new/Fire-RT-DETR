"""
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
https://github.com/facebookresearch/detr/blob/main/util/box_ops.py
"""

# 模块说明：
# - 提供常用的边界框（bounding box）工具函数，包括格式转换、IoU 计算、广义 IoU（GIoU）
#   以及从二值掩码计算包围框等。
# - 这些函数在目标检测、掩码处理与目标匹配（如 DETR / DEIM 的匹配算法）中被频繁使用。

import torch
from torch import Tensor
from torchvision.ops.boxes import box_area


def box_cxcywh_to_xyxy(x):
    # 将中心坐标 + 宽高表示 (cx, cy, w, h) 转换为左上右下 (x0, y0, x1, y1)
    # 输入: x: Tensor[...,4]，按最后一维为 (cx, cy, w, h)
    # 返回: Tensor[...,4]，按最后一维为 (x0, y0, x1, y1)
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w.clamp(min=0.0)), (y_c - 0.5 * h.clamp(min=0.0)),
        (x_c + 0.5 * w.clamp(min=0.0)), (y_c + 0.5 * h.clamp(min=0.0))]
    return torch.stack(b, dim=-1)


def box_xyxy_to_cxcywh(x: Tensor) -> Tensor:
    # 将左上右下 (x0, y0, x1, y1) 转换为中心 + 宽高 (cx, cy, w, h)
    # 输入: x: Tensor[...,4]
    # 返回: Tensor[...,4]
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1) / 2, (y0 + y1) / 2,
        (x1 - x0), (y1 - y0)]
    return torch.stack(b, dim=-1)


# modified from torchvision to also return the union
def box_iou(boxes1: Tensor, boxes2: Tensor):
    # 计算两组 boxes 的逐对 IoU（Intersection over Union）以及它们的 union 面积
    # boxes1: Tensor[N,4], boxes2: Tensor[M,4]，格式均为 (x0,y0,x1,y1)
    # 返回: iou: Tensor[N,M], union: Tensor[N,M]
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # 左上角坐标 [N,M,2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # 右下角坐标 [N,M,2]

    wh = (rb - lt).clamp(min=0)  # 有效交集宽高 [N,M,2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # 交集面积 [N,M]

    union = area1[:, None] + area2 - inter

    iou = inter / union
    return iou, union


def generalized_box_iou(boxes1, boxes2):
    """
    Generalized IoU from https://giou.stanford.edu/

    The boxes should be in [x0, y0, x1, y1] format

    Returns a [N, M] pairwise matrix, where N = len(boxes1)
    and M = len(boxes2)
    """
    # 计算 Generalized IoU (GIoU)
    # GIoU = IoU - (|C 6 U|) / |C|, 其中 C 为包含两框的最小闭包框
    # 输入 boxes 格式同上，返回 Tensor[N,M]
    # 检查 boxes 是否退化（x1>=x0, y1>=y0）以避免 inf/nan
    import traceback
    def _summ(t):
        return {
            'shape': tuple(t.shape),
            'min': float(t.min().item()) if t.numel()>0 else None,
            'max': float(t.max().item()) if t.numel()>0 else None,
            'mean': float(t.mean().item()) if t.numel()>0 else None,
            'std': float(t.std().item()) if t.numel()>0 else None,
            'nan_any': bool(torch.isnan(t).any().item()),
            'inf_any': bool(torch.isinf(t).any().item()),
        }
    bad1 = ~((boxes1[:, 2:] >= boxes1[:, :2]).all())
    bad2 = ~((boxes2[:, 2:] >= boxes2[:, :2]).all())
    if bad1 or bad2 or torch.isnan(boxes1).any() or torch.isnan(boxes2).any() or torch.isinf(boxes1).any() or torch.isinf(boxes2).any():
        print("[GIoU DEBUG] Bad boxes detected! boxes1/boxes2 stats:")
        print("boxes1:", _summ(boxes1))
        print("boxes2:", _summ(boxes2))
        print("boxes1[:10]:", boxes1[:10])
        print("boxes2[:10]:", boxes2[:10])
        print('Call stack:\n', ''.join(traceback.format_stack(limit=8)))
        try:
            torch.save({'boxes1': boxes1.detach().cpu(), 'boxes2': boxes2.detach().cpu()}, '/tmp/giou_bad_boxes.pt')
        except Exception:
            pass
    assert (boxes1[:, 2:] >= boxes1[:, :2]).all(), 'boxes1 has invalid box (x2< x1 or y2< y1) or NaN/Inf.'
    assert (boxes2[:, 2:] >= boxes2[:, :2]).all(), 'boxes2 has invalid box (x2< x1 or y2< y1) or NaN/Inf.'
    iou, union = box_iou(boxes1, boxes2)

    lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])

    wh = (rb - lt).clamp(min=0)  # [N,M,2]
    area = wh[:, :, 0] * wh[:, :, 1]

    # GIoU 通过惩罚包围盒与 union 之间的差来扩展 IoU，便于在非重叠情况也能传递梯度
    return iou - (area - union) / area


def masks_to_boxes(masks):
    """Compute the bounding boxes around the provided masks

    The masks should be in format [N, H, W] where N is the number of masks, (H, W) are the spatial dimensions.

    Returns a [N, 4] tensors, with the boxes in xyxy format
    """
    # 将二值掩码转换为每个掩码的最小外接框（xyxy 格式）
    # masks: Tensor[N, H, W]，元素为 0/1 或概率值（>0 被视为前景）
    if masks.numel() == 0:
        return torch.zeros((0, 4), device=masks.device)

    h, w = masks.shape[-2:]

    # 构造坐标网格，用于计算每个前景像素的 x/y 值
    y = torch.arange(0, h, dtype=torch.float)
    x = torch.arange(0, w, dtype=torch.float)
    y, x = torch.meshgrid(y, x)

    # 计算每个 mask 在 x 方向上的最大/最小位置
    x_mask = (masks * x.unsqueeze(0))
    x_max = x_mask.flatten(1).max(-1)[0]
    x_min = x_mask.masked_fill(~(masks.bool()), 1e8).flatten(1).min(-1)[0]

    # 计算每个 mask 在 y 方向上的最大/最小位置
    y_mask = (masks * y.unsqueeze(0))
    y_max = y_mask.flatten(1).max(-1)[0]
    y_min = y_mask.masked_fill(~(masks.bool()), 1e8).flatten(1).min(-1)[0]

    # 返回形状 [N,4] 的 boxes (x_min, y_min, x_max, y_max)
    return torch.stack([x_min, y_min, x_max, y_max], 1)