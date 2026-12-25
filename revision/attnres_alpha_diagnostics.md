# AttnRes depth-attention weight diagnostics (P0)

- config: `DEIM-main/configs/paper_v2/v2_dhf_attnres_nocoordatt_seed0.yml`
- checkpoint: `outputs/paper_v2/v2_dhf_attnres_nocoordatt_seed0/best_stg2.pth` (ema.module)
- batches: 8; positions counted per module: 65536
- normalized entropy = entropy / log(T): 1.0 = uniform softmax, 0 = one-hot selection
- candidate order: [current_mem, mem_0, mem_1, ...]

| module | T | norm_entropy | mean_max_alpha | uniform_max(1/T) | frac max<0.5 | frac max>0.7 | mean alpha per candidate |
|---|---:|---:|---:|---:|---:|---:|---|
| backbone.res_layers.2.blocks.0.fusion | 2 | 1.0000 | 0.5003 | 0.5000 | 0.0000 | 0.0000 | [0.5003, 0.4997] |
| backbone.res_layers.2.blocks.1.fusion | 3 | 1.0000 | 0.3335 | 0.3333 | 1.0000 | 0.0000 | [0.3335, 0.3331, 0.3335] |
| backbone.res_layers.2.blocks.2.fusion | 4 | 1.0000 | 0.2501 | 0.2500 | 1.0000 | 0.0000 | [0.2501, 0.2498, 0.2501, 0.2501] |
| backbone.res_layers.2.blocks.3.fusion | 5 | 1.0000 | 0.2000 | 0.2000 | 1.0000 | 0.0000 | [0.2, 0.1999, 0.2, 0.2, 0.2] |
| backbone.res_layers.2.blocks.4.fusion | 6 | 1.0000 | 0.1667 | 0.1667 | 1.0000 | 0.0000 | [0.1666, 0.1666, 0.1667, 0.1667, 0.1667, 0.1667] |
| backbone.res_layers.3.blocks.0.fusion | 2 | 1.0000 | 0.5017 | 0.5000 | 0.0000 | 0.0000 | [0.4987, 0.5013] |
| backbone.res_layers.3.blocks.1.fusion | 3 | 0.9992 | 0.3423 | 0.3333 | 1.0000 | 0.0000 | [0.317, 0.342, 0.341] |
