# AttnRes depth-attention weight diagnostics (P0)

- config: `DEIM-main/configs/paper_v2/v2_dhf_attnres_center_seed0.yml`
- checkpoint: `outputs/paper_v2/v2_dhf_attnres_center_seed0/best_stg1.pth` (ema.module)
- batches: 8; positions counted per module: 65536
- normalized entropy = entropy / log(T): 1.0 = uniform softmax, 0 = one-hot selection
- candidate order: [current_mem, mem_0, mem_1, ...]

| module | T | norm_entropy | mean_max_alpha | uniform_max(1/T) | frac max<0.5 | frac max>0.7 | mean alpha per candidate |
|---|---:|---:|---:|---:|---:|---:|---|
| backbone.res_layers.2.blocks.0.fusion | 2 | 0.9998 | 0.5037 | 0.5000 | 0.0000 | 0.0000 | [0.5029, 0.4971] |
| backbone.res_layers.2.blocks.1.fusion | 3 | 0.9999 | 0.3367 | 0.3333 | 1.0000 | 0.0000 | [0.3304, 0.3332, 0.3364] |
| backbone.res_layers.2.blocks.2.fusion | 4 | 0.9990 | 0.2600 | 0.2500 | 1.0000 | 0.0000 | [0.2343, 0.2517, 0.2599, 0.2541] |
| backbone.res_layers.2.blocks.3.fusion | 5 | 0.9996 | 0.2073 | 0.2000 | 1.0000 | 0.0000 | [0.1928, 0.1975, 0.1993, 0.2033, 0.2071] |
| backbone.res_layers.2.blocks.4.fusion | 6 | 0.9998 | 0.1715 | 0.1667 | 1.0000 | 0.0000 | [0.1647, 0.163, 0.166, 0.1664, 0.1713, 0.1686] |
| backbone.res_layers.3.blocks.0.fusion | 2 | 0.9797 | 0.5664 | 0.5000 | 0.0000 | 0.0013 | [0.4339, 0.5661] |
| backbone.res_layers.3.blocks.1.fusion | 3 | 0.9402 | 0.4111 | 0.3333 | 1.0000 | 0.0000 | [0.1959, 0.3931, 0.4109] |
