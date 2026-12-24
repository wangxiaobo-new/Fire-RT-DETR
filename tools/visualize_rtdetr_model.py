#!/usr/bin/env python3
"""Quick visualizer for RTDETRTransformerv2.
Creates a small model instance, runs a forward pass on fake features,
and prints module tree, total params, and output shapes.
"""
import os
import sys
# Ensure repo packages are importable. add DEIM-main to sys.path so
# `engine.deim` can be imported when running this script from workspace root.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'DEIM-main')))

import torch

from engine.deim.rtdetrv2_decoder import RTDETRTransformerv2
from engine.deim.dfine_decodeer import DFINETransformer

def main():
    # instantiate a compact model (CPU-friendly)
    model = RTDETRTransformerv2(
        num_classes=2,
        hidden_dim=128,
        num_queries=100,
        num_layers=3,
        feat_channels=[64, 128, 256],
        feat_strides=[8, 16, 32],
        num_levels=3,
    )

    model.eval()
    print("Model summary:")
    print(model)

    total = sum(p.numel() for p in model.parameters())
    print(f"Total params: {total:,}")

    # fake backbone outputs matching feat_channels
    feats = [torch.randn(1, 64, 64, 64), torch.randn(1, 128, 32, 32), torch.randn(1, 256, 16, 16)]

    with torch.no_grad():
        out = model(feats)

    print("\nOutput keys and shapes:")
    for k, v in out.items():
        try:
            print(f"- {k}: {v.shape}")
        except Exception:
            print(f"- {k}: (type) {type(v)}")


if __name__ == '__main__':
    main()
