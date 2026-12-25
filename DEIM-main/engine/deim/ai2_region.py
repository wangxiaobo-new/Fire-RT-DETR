"""AI2: one-class fire, normalized cxcywh, no mixup. No state cached across batches."""
import torch
from torch import nn
from torch.nn import functional as F


class RegionHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # Do not consume initialization RNG before the downstream decoder.
        self.weight = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        z = F.conv2d(x, self.weight, self.bias)
        return z, 0.5 + z.sigmoid()


def apply_c3(core, x, head, mode, scale=1.):
    if mode == 'off':
        return (core(x) if scale == 1. else core(x, region_gain=scale)), None
    z, gain = head(x)
    if mode == 'aux':
        return core(x), z
    if mode == 'full':
        return gain * core(x), z
    if mode == 'mean':
        gain = gain.mean((-2, -1), keepdim=True)
    return core(x, region_gain=gain), z


@torch.no_grad()
def regions(z, targets):
    b, c, h, w = z.shape
    if len(targets) != b or c != 1:
        raise ValueError('Expected one map per image')
    x = torch.arange(w, device=z.device)
    y = torch.arange(h, device=z.device)
    pos = torch.zeros_like(z, dtype=torch.bool)
    valid = torch.ones_like(pos)
    for i, target in enumerate(targets):
        if 'mixup' in target:
            raise ValueError('Mixup is outside the AI2 protocol')
        boxes = target['boxes'].to(device=z.device, dtype=torch.float32)
        if boxes.ndim != 2 or boxes.shape[-1] != 4 or not torch.isfinite(boxes).all() or (boxes.abs() > 1.001).any():
            raise ValueError('Expected finite normalized cxcywh')
        if 'region_valid' in target:
            # Boolean full image validity, False for padding or uncertain regions.
            invalid = (~target['region_valid'].bool()).to(z.device).float()[None, None]
            valid[i] = F.adaptive_max_pool2d(invalid, (h, w))[0] == 0
        center, half = boxes[:, :2], boxes[:, 2:] / 2
        lo, hi = [(p.clamp(0, 1) * p.new_tensor([w, h])) for p in (center-half, center+half)]
        good = (hi > lo).all(1)
        lo, hi = lo[good], hi[good]
        ix = (x < hi[:, 0:1]) & (x + 1 > lo[:, 0:1])
        iy = (y < hi[:, 1:2]) & (y + 1 > lo[:, 1:2])
        pos[i, 0] = (iy[:, :, None] & ix[:, None, :]).any(0)
        if not good.any() and not target.get('region_verified_empty', False):
            valid[i] = False  # never assume an unannotated image is a verified negative
    neg = F.max_pool2d(pos.float(), 3, 1, 1) == 0
    return pos & valid, neg & valid


def region_loss(z, targets):
    pos, neg = regions(z, targets)
    z = z.float()
    counts = torch.stack([pos.sum(), neg.sum()]).float()
    world = 1
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(counts)
        world = torch.distributed.get_world_size()
    sums = torch.stack([(F.softplus(-z)*pos).sum(), (F.softplus(z)*neg).sum()])
    return world * (sums / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)
