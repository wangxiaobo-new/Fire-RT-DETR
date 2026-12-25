"""
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
"""

import torch.nn as nn
from ..core import register


__all__ = ['DEIM', ]


@register()
class DEIM(nn.Module):
    # 注：`DEIM` 顶层模型容器
    # 简要：封装 backbone、encoder、decoder 三个主要模块。模型实例通常由配置注入对应子模块。
    # - `forward(x, targets=None)`: 依次调用 backbone -> encoder -> decoder，返回 decoder 的输出（包含预测 logits/boxes 等）。
    # - `deploy()`: 将模型切换为推理/部署模式，遍历子模块如存在 `convert_to_deploy` 方法则调用之，以替换训练时的分支为推理友好的实现。
    __inject__ = ['backbone', 'encoder', 'decoder', ]

    def __init__(self, \
        backbone: nn.Module,
        encoder: nn.Module,
        decoder: nn.Module,
    ):
        super().__init__()
        self.backbone = backbone
        self.decoder = decoder
        self.encoder = encoder

    def forward(self, x, targets=None):
        # 前向流水：backbone -> encoder -> decoder
        x = self.backbone(x)
        x = self.encoder(x)
        if self.training and getattr(self.encoder, 'ai2_supervised', False):
            feats, logits = x
            x = self.decoder(feats, targets)
            x['aux_region_logits'] = logits
        else:
            x = self.decoder(x, targets)

        return x

    def deploy(self, ):
        # 部署流程：eval 模式 + 将支持的模块（如 RepVGG/可融合模块）转换为 deploy 形态
        self.eval()
        for m in self.modules():
            if hasattr(m, 'convert_to_deploy'):
                m.convert_to_deploy()
        return self
