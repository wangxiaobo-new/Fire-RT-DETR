"""Smoke test for config-driven freezing (no pytest required).

Run:  python DEIM-main/tests/test_freeze_utils.py
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / 'DEIM-main'))
sys.path.insert(0, str(REPO_ROOT))

from engine.misc.freeze_utils import apply_freeze_spec, enforce_frozen_eval  # noqa: E402


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8))
        self.decoder = nn.Sequential(nn.Conv2d(8, 4, 1), nn.BatchNorm2d(4))


def main():
    model = ToyModel()
    summary = apply_freeze_spec(model, {'trainable_modules': ['decoder'], 'freeze_bn_stats': True})
    assert summary['trainable_parameters'] == sum(p.numel() for p in model.decoder.parameters())
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.decoder.parameters())

    model.train()
    enforce_frozen_eval(model)
    assert not model.backbone[1].training
    assert model.decoder[1].training

    x = torch.randn(2, 3, 8, 8)
    loss = model.decoder(model.backbone(x)).sum()
    loss.backward()
    assert all(p.grad is None for p in model.backbone.parameters())
    assert all(p.grad is not None for p in model.decoder.parameters() if p.requires_grad)

    model2 = ToyModel()
    apply_freeze_spec(
        model2,
        {'trainable_params': ['decoder'], 'frozen_params': ['decoder\\.0'], 'freeze_bn_stats': False},
    )
    assert all(not p.requires_grad for p in model2.decoder[0].parameters())
    assert all(p.requires_grad for p in model2.decoder[1].parameters())
    print('test_freeze_utils: OK')


if __name__ == '__main__':
    main()
