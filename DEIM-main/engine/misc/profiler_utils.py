"""
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
"""

import copy
import math
import torch
import torch.nn.functional as F
from typing import Tuple

def stats(
    cfg,
    input_shape: Tuple=(1, 3, 640, 640), ) -> Tuple[int, dict]:

    # Delay optional dependency import until profiling is requested.
    from calflops import calculate_flops

    base_size = cfg.train_dataloader.collate_fn.base_size
    input_shape = (1, 3, base_size, base_size)

    model_for_info = copy.deepcopy(cfg.model).deploy()

    # Wrap model to accept a single image tensor and convert it to
    # a list of multi-scale feature tensors when the model expects that.
    class _FlopsWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
            # try to infer expected feature specs from the model
            self.in_channels = getattr(model, 'in_channels', None)
            self.feat_strides = getattr(model, 'feat_strides', None)

        def forward(self, x):
            # If model expects a list of features, transform the single image
            if isinstance(x, torch.Tensor) and self.in_channels is not None and self.feat_strides is not None:
                B, C_in, H, W = x.shape
                feats = []
                for c, s in zip(self.in_channels, self.feat_strides):
                    h = max(1, H // int(s))
                    w = max(1, W // int(s))
                    t = F.adaptive_avg_pool2d(x, (h, w))
                    # expand channels to match expected `c` without learnable params
                    if C_in == c:
                        t_c = t
                    else:
                        reps = math.ceil(c / C_in)
                        t_c = t.repeat(1, reps, 1, 1)[:, :c, :, :]
                    feats.append(t_c)
                return self.model(feats)
            # fallback: pass through
            return self.model(x)

    wrapper = _FlopsWrapper(model_for_info)

    flops, macs, _ = calculate_flops(model=wrapper,
                                        input_shape=input_shape,
                                        output_as_string=True,
                                        output_precision=4,
                                        print_detailed=False)
    params = sum(p.numel() for p in model_for_info.parameters())
    del model_for_info

    return params, {"Model FLOPs:%s   MACs:%s   Params:%s" %(flops, macs, params)}
