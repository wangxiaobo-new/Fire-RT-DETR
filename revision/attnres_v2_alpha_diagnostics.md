# AttnRes depth-attention weight diagnostics (P0)

- config: `DEIM-main/configs/paper_v2/v2_dhf_attnresv2_nocoordatt_seed0.yml`
- checkpoint: `outputs/paper_v2/v2_dhf_attnresv2_nocoordatt_seed0/best_stg2.pth` (ema.module)
- batches: 8; positions counted per module: 65536
- normalized entropy = entropy / log(T): 1.0 = uniform softmax, 0 = one-hot selection
- candidate order: [current_mem, mem_0, mem_1, ...]

| module | T | norm_entropy | mean_max_alpha | uniform_max(1/T) | frac max<0.5 | frac max>0.7 | mean alpha per candidate |
|---|---:|---:|---:|---:|---:|---:|---|
| backbone.res_layers.2.blocks.0.fusion | 2 | 0.9998 | 0.5035 | 0.5000 | 0.0000 | 0.0000 | [0.5012, 0.4988] |
| backbone.res_layers.2.blocks.1.fusion | 3 | 0.9999 | 0.3370 | 0.3333 | 1.0000 | 0.0000 | [0.3286, 0.3347, 0.3367] |
| backbone.res_layers.2.blocks.2.fusion | 4 | 0.9999 | 0.2528 | 0.2500 | 1.0000 | 0.0000 | [0.2457, 0.2509, 0.2527, 0.2507] |
| backbone.res_layers.2.blocks.3.fusion | 5 | 0.9998 | 0.2026 | 0.2000 | 1.0000 | 0.0000 | [0.1931, 0.2011, 0.2019, 0.2022, 0.2017] |
| backbone.res_layers.2.blocks.4.fusion | 6 | 0.9999 | 0.1684 | 0.1667 | 1.0000 | 0.0000 | [0.164, 0.1674, 0.1678, 0.1673, 0.1677, 0.1658] |
| backbone.res_layers.3.blocks.0.fusion | 2 | 0.9529 | 0.6047 | 0.5000 | 0.0000 | 0.0931 | [0.3953, 0.6047] |
| backbone.res_layers.3.blocks.1.fusion | 3 | 0.9314 | 0.4330 | 0.3333 | 0.8632 | 0.0000 | [0.1877, 0.4259, 0.3864] |
