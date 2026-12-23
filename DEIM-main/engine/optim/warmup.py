"""
Copied from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

from torch.optim.lr_scheduler import LRScheduler, CosineAnnealingLR

from ..core import register

#实现按步（step）调整优化器参数组的 learning rate（LR）以实现 warmup
class Warmup(object):
    def __init__(self, lr_scheduler: LRScheduler, warmup_duration: int, last_step: int=-1) -> None:
        self.lr_scheduler = lr_scheduler
        self.warmup_end_values = [pg['lr'] for pg in lr_scheduler.optimizer.param_groups]
        self.last_step = last_step
        self.warmup_duration = warmup_duration
        self.step()

    def state_dict(self):
        return {k: v for k, v in self.__dict__.items() if k != 'lr_scheduler'}

    def load_state_dict(self, state_dict):
        self.__dict__.update(state_dict)

    def get_warmup_factor(self, step, **kwargs):
        raise NotImplementedError

    def step(self, ):
        self.last_step += 1
        if self.last_step >= self.warmup_duration:
            return
        factor = self.get_warmup_factor(self.last_step)
        for i, pg in enumerate(self.lr_scheduler.optimizer.param_groups):
            pg['lr'] = factor * self.warmup_end_values[i]

    def finished(self, ):
        if self.last_step >= self.warmup_duration:
            return True
        return False


@register()
class LinearWarmup(Warmup):
    def __init__(self, lr_scheduler: LRScheduler, warmup_duration: int, last_step: int = -1) -> None:
        super().__init__(lr_scheduler, warmup_duration, last_step)

    def get_warmup_factor(self, step):
        return min(1.0, (step + 1) / self.warmup_duration)


@register()
class CosineAnnealingWarmup(object):
    """
    Wrapper that composes `CosineAnnealingLR` with an optional `Warmup`.

    Behavior:
    - Always advances the internal `CosineAnnealingLR` state when `step()` is called.
    - If a warmup duration is provided and warmup is not finished, `LinearWarmup.step()`
      will overwrite optimizer `lr` values with the warmup factor * captured end LRs.

    Usage:
        wrapper = CosineAnnealingWarmup(optimizer, T_max=100, eta_min=0, warmup_duration=500)
        # in training loop: wrapper.step()
    """

    def __init__(self, optimizer, T_max, eta_min=0, warmup_duration: int = 0, last_epoch: int = -1):
        # create an actual CosineAnnealingLR scheduler to manage the cosine schedule
        self.scheduler = CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min, last_epoch=last_epoch)
        # optional LinearWarmup that will override lr values while active
        self.warmup = None
        if warmup_duration and warmup_duration > 0:
            self.warmup = LinearWarmup(self.scheduler, warmup_duration=warmup_duration, last_step=last_epoch)

    def step(self, epoch=None):
        # advance cosine scheduler state (keep internal counters in sync)
        if epoch is None:
            self.scheduler.step()
        else:
            self.scheduler.step(epoch)

        # if warmup is active, apply/override optimizer lr with warmup factor
        if self.warmup is not None and not self.warmup.finished():
            self.warmup.step()

    def state_dict(self):
        sd = {'scheduler': self.scheduler.state_dict()}
        if self.warmup is not None:
            sd['warmup'] = self.warmup.state_dict()
        return sd

    def load_state_dict(self, state_dict):
        if 'scheduler' in state_dict:
            self.scheduler.load_state_dict(state_dict['scheduler'])
        if 'warmup' in state_dict and self.warmup is not None:
            self.warmup.load_state_dict(state_dict['warmup'])

    @property
    def optimizer(self):
        return self.scheduler.optimizer
