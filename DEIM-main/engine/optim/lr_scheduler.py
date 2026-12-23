"""
DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
"""

import math
import logging
from functools import partial

# 模块级 logger，便于替换 print 为 logger.info
logger = logging.getLogger(__name__)


def flat_cosine_schedule(total_iter, warmup_iter, flat_iter, no_aug_iter, current_iter, init_lr, min_lr):
    """
    Computes the learning rate using a warm-up, flat, and cosine decay schedule.

    Args:
        total_iter (int): Total number of iterations.
        warmup_iter (int): Number of iterations for warm-up phase.
        flat_iter (int): Number of iterations for flat phase.
        no_aug_iter (int): Number of iterations for no-augmentation phase.
        current_iter (int): Current iteration.
        init_lr (float): Initial learning rate.
        min_lr (float): Minimum learning rate.

    Returns:
        float: Calculated learning rate.
    """
    # 中文说明：
    # total_iter：训练总步数（通常 = iter_per_epoch * total_epochs）
    # warmup_iter：warmup 阶段的步数（从非常小的 lr 线性/平方增长到 init_lr）
    # flat_iter：保持初始 lr 不变的步数阈值（flat 阶段结束的迭代索引）
    # no_aug_iter：训练末期禁用增强的步数（返回 min_lr）
    # current_iter：当前步数（从 0 或 1 开始，取决于调用约定）
    # init_lr：目标初始学习率（warmup 结束后和 flat 期内使用的 lr）
    # min_lr：最小学习率（余弦退火的下限，no-augmentation 期间使用）
    if current_iter <= warmup_iter:#：warmup 阶段
        return init_lr * (current_iter / float(warmup_iter)) ** 2
    elif warmup_iter < current_iter <= flat_iter:# lr 不变的步数阈值
        return init_lr
    elif current_iter >= total_iter - no_aug_iter:
        return min_lr
    else:# 余弦退火阶段
        cosine_decay = 0.5 * (1 + math.cos(math.pi * (current_iter - flat_iter) /
                                           (total_iter - flat_iter - no_aug_iter)))
        return min_lr + (init_lr - min_lr) * cosine_decay


class FlatCosineLRScheduler:
    """
    Learning rate scheduler with warm-up, optional flat phase, and cosine decay following RTMDet.

    Args:
        optimizer (torch.optim.Optimizer): Optimizer instance.
        lr_gamma (float): Scaling factor for the minimum learning rate.
        iter_per_epoch (int): Number of iterations per epoch.
        total_epochs (int): Total number of training epochs.
        warmup_epochs (int): Number of warm-up epochs.
        flat_epochs (int): Number of flat epochs (for flat-cosine scheduler).
        no_aug_epochs (int): Number of no-augmentation epochs.
    """
    # 中文说明：
    # 该类将 epoch 单位的设置转换为 step（iteration）级别并使用 flat+cosine 的 learning rate 曲线。
    # - lr_gamma: 用于计算 min_lr = base_lr * lr_gamma，通常 lr_gamma <= 1。
    # - iter_per_epoch/total_epochs: 用于将 epoch 转为总步数 total_iter。
    # - warmup/flat/no_aug 均支持以 epoch 为单位输入，后续会转换为步数用于 schedule 计算。
    def __init__(self, optimizer, lr_gamma, iter_per_epoch, total_epochs, 
                 warmup_iter, flat_epochs, no_aug_epochs, scheduler_type="cosine"):
        # 从 optimizer.param_groups 中读取用于计算的基础 lr。
        # 优先读取 'initial_lr'（若构建 optimizer 时已保存），否则回退到当前 'lr'，并打印警告。
        self.base_lrs = []
        for i, group in enumerate(optimizer.param_groups):
            if "initial_lr" in group:
                base = group["initial_lr"]
            elif "lr" in group:
                base = group["lr"]
                logger.warning(f"optimizer.param_groups[{i}] missing 'initial_lr', using current 'lr'={base} as base_lrs")
            else:
                base = 0.0
                logger.warning(f"optimizer.param_groups[{i}] has no 'initial_lr' or 'lr'; defaulting base_lr to 0.0")
            self.base_lrs.append(base)
        # min_lr = base_lr * lr_gamma（可用于在余弦退火末端的下界）
        self.min_lrs = [base_lr * lr_gamma for base_lr in self.base_lrs]

        # 把 epoch 单位转换为 iteration 单位用于 schedule
        total_iter = int(iter_per_epoch * total_epochs)
        no_aug_iter = int(iter_per_epoch * no_aug_epochs)
        flat_iter = int(iter_per_epoch * flat_epochs)

        # 输出当前计算的关键参数（有助于调试），详细中文说明，记录到 logger
        logger.info("[学习率调度器初始化] 计算得到的关键参数：")
        logger.info(f"  基础学习率 base_lrs: {self.base_lrs}")
        logger.info(f"  最小学习率 min_lrs (base_lrs * lr_gamma): {self.min_lrs}")
        logger.info(f"  总训练步数 total_iter (iter_per_epoch * total_epochs): {total_iter}")
        logger.info(f"  warmup 步数 warmup_iter: {warmup_iter}")
        logger.info(f"  flat 阶段结束步 flat_iter: {flat_iter}")
        logger.info(f"  no-augmentation 末端步数 no_aug_iter: {no_aug_iter}")
        print("Learning Rate Scheduler Configurations:")
        print(f"  Base LRs: {self.base_lrs}")
        print(f"  Min LRs: {self.min_lrs}")
        print(f"  Total Iterations: {total_iter}")
        print(f"  Warmup Iterations: {warmup_iter}")
        print(f"  Flat Iterations: {flat_iter}")
        print(f"  No-Augmentation Iterations: {no_aug_iter}")
        # 使用 partial 固定 schedule 的前置参数，后续传入 current_iter/init_lr/min_lr
        self.lr_func = partial(flat_cosine_schedule, total_iter, warmup_iter, flat_iter, no_aug_iter)

    def step(self, current_iter, optimizer):
        """
        Updates the learning rate of the optimizer at the current iteration.

        Args:
            current_iter (int): Current iteration.
            optimizer (torch.optim.Optimizer): Optimizer instance.
        """
        # 对每个 param_group 计算并写回 lr
        for i, group in enumerate(optimizer.param_groups):
            group["lr"] = self.lr_func(current_iter, self.base_lrs[i], self.min_lrs[i])
        return optimizer
