"""
DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from D-FINE (https://github.com/Peterande/D-FINE)
Copyright (c) 2024 D-FINE authors. All Rights Reserved.
"""

# 模块说明：数据变换容器与调度器
# - 本文件定义了 `Compose` 容器类（继承 torchvision.transforms.v2 的 Compose），
#   用于组织一系列数据增强 / 变换操作，并提供基于 epoch 或样本计数的调度策略（policy）。
# - 支持从全局配置 `GLOBAL_CONFIG` 按名称动态构建变换模块，并在训练期间控制 Mosaic / ZoomOut 等增强的启用时机。

import torch
import torch.nn as nn

import torchvision
import torchvision.transforms.v2 as T

from typing import Any, Dict, List, Optional

from ._transforms import EmptyTransform
from ...core import register, GLOBAL_CONFIG
torchvision.disable_beta_transforms_warning()
import random


@register()
class Compose(T.Compose):
    # 类 `Compose`:
    # 简要：扩展自 torchvision 的 `Compose`，用于将多种变换按序组合并在运行时按策略启/禁特定变换。
    # 主要功能：
    # - 支持从配置字典动态实例化变换模块（通过 GLOBAL_CONFIG）。
    # - 支持基于 epoch 或样本数的调度策略（policy），以及以概率开启的 Mosaic 数据增强。
    def __init__(self, ops, policy=None, mosaic_prob=-0.1) -> None:
        transforms = []
        if ops is not None:
            for op in ops:
                if isinstance(op, dict):
                    name = op.pop('type')
                    transform = getattr(GLOBAL_CONFIG[name]['_pymodule'], GLOBAL_CONFIG[name]['_name'])(**op)
                    transforms.append(transform)
                    op['type'] = name
                    print("     ### Transform @{} ###    ".format(type(transform).__name__))

                elif isinstance(op, nn.Module):
                    transforms.append(op)

                else:
                    raise ValueError('')
        else:
            transforms =[EmptyTransform(), ]

        super().__init__(transforms=transforms)

        self.mosaic_prob = mosaic_prob
        if policy is None:
            policy = {'name': 'default'}
        else:
            if self.mosaic_prob > 0: 
                print("     ### Mosaic with Prob.@{} and ZoomOut/IoUCrop existed ### ".format(self.mosaic_prob))
            print("     ### ImgTransforms Epochs: {} ### ".format(policy['epoch']))
            print('     ### Policy_ops@{} ###'.format(policy['ops']))
        self.global_samples = 0
        self.policy = policy

    def forward(self, *inputs: Any) -> Any:
        # forward：根据当前 policy 名称选择具体的执行函数（default/stop_epoch/stop_sample）
        return self.get_forward(self.policy['name'])(*inputs)

    def get_forward(self, name):
        forwards = {
            'default': self.default_forward,
            'stop_epoch': self.stop_epoch_forward,
            'stop_sample': self.stop_sample_forward,
        }
        return forwards[name]

    def default_forward(self, *inputs: Any) -> Any:
        # 默认执行路径：按顺序执行所有变换，不做任何额外调度判断
        sample = inputs if len(inputs) > 1 else inputs[0]
        for transform in self.transforms:
            sample = transform(sample)
        return sample

    def stop_epoch_forward(self, *inputs: Any):
        # stop_epoch_forward：基于 epoch 的调度函数
        # 说明：根据 dataset 的 `epoch` 与 policy 配置，决定在训练的不同阶段是否启用某些增强（例如 Mosaic），
        #       支持两种 policy 表示：
        #       - 当 policy['epoch'] 为长度为 3 的列表时，表示 4 个阶段的调度（阶段划分与 Mosaic 概率控制）。
        #       - 否则，将把 policy['epoch'] 视为单一的阈值，超过阈值时关闭 policy 指定的 ops。
        sample = inputs if len(inputs) > 1 else inputs[0]
        dataset = sample[-1]
        cur_epoch = dataset.epoch
        policy_ops = self.policy['ops']
        policy_epoch = self.policy['epoch']

        if isinstance(policy_epoch, list) and len(policy_epoch) == 3:     # 4-stages
            if policy_epoch[0] <= cur_epoch < policy_epoch[1]:#[a b c]在ac段间
                with_mosaic = random.random() <= self.mosaic_prob       # Probability for Mosaic
            else:
                with_mosaic = False
            for transform in self.transforms:
                # 第一阶段或最后阶段对 policy_ops 中的变换禁用
                if (type(transform).__name__ in policy_ops and cur_epoch < policy_epoch[0]):   # first stage: NoAug
                    pass
                elif (type(transform).__name__ in policy_ops and cur_epoch >= policy_epoch[-1]):    # last stage: NoAug
                    pass
                else:
                    # 在指定区间内，根据概率决定是否使用 Mosaic
                    if (type(transform).__name__ == 'Mosaic' and not with_mosaic):      #[b c]
                        pass
                    # Mosaic 与某些变换（如 RandomZoomOut/RandomIoUCrop）互斥
                    elif (type(transform).__name__ == 'RandomZoomOut' or type(transform).__name__ == 'RandomIoUCrop') and with_mosaic:      
                        pass
                    else:
                        sample = transform(sample)
        else:   # the default data scheduler
            for transform in self.transforms:
                if type(transform).__name__ in policy_ops and cur_epoch >= policy_epoch:
                    pass
                else:
                    sample = transform(sample)

        return sample


    def stop_sample_forward(self, *inputs: Any):
        # stop_sample_forward：基于样本计数的调度函数
        # 说明：当全局样本计数达到 policy 指定的阈值时，停止应用 policy_ops 中列出的变换。
        sample = inputs if len(inputs) > 1 else inputs[0]
        dataset = sample[-1]

        cur_epoch = dataset.epoch
        policy_ops = self.policy['ops']
        policy_sample = self.policy['sample']

        for transform in self.transforms:
            if type(transform).__name__ in policy_ops and self.global_samples >= policy_sample:
                pass
            else:
                sample = transform(sample)

        self.global_samples += 1

        return sample
