"""AI2 independent review: matched interventions, not measured improvements."""
import torch
from torch import nn


class AI2Depth(nn.Module):
    def __init__(self, mem_channels, num_blocks, mode):
        super().__init__()
        if mode not in ('self', 'uniform', 'center', 'centermean'):
            raise ValueError(mode)
        self.mode = mode
        self.num_blocks = num_blocks
        self.query = nn.Parameter(torch.zeros(mem_channels))
        self.out_proj = nn.Conv2d(mem_channels, mem_channels, 1, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        self.scale = mem_channels ** -0.5

    def forward(self, query_idx, current_mem, history_mem_list):
        if len(history_mem_list) + 1 != self.num_blocks:
            raise ValueError('Unexpected history length')
        v = torch.stack([current_mem, *history_mem_list], dim=1)
        if self.mode == 'self':
            mixed = current_mem
        elif self.mode == 'uniform':
            mixed = v.mean(1)
        elif self.mode == 'centermean':
            mixed = (v - current_mem.unsqueeze(1)).mean(1)
        else:
            x = v.float()
            keys = x * torch.rsqrt(x.square().mean(2, keepdim=True) + 1e-6)
            scores = (keys * self.query.float().view(1, 1, -1, 1, 1)).sum(2) * self.scale
            weights = scores.softmax(1).to(v.dtype)
            mixed = ((v - current_mem.unsqueeze(1)) * weights.unsqueeze(2)).sum(1)
        # In fixed controls the query is deliberately inactive (zero gradient).
        return current_mem + self.out_proj(mixed) + 0.0 * self.query[0]
