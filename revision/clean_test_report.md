# Clean test diagnostics (B6 false positives + B7 size analysis)

> GT: `VMamba/imagedata/clean_split_v2/test/annotations_for_training.json`; test images 74, instances 87, negative images 11.

## 1. GT size statistics (B7)

- bbox area px^2: mean=14320.2, median=9410.0, p10=1129.1, p25=4032.3, p75=20031.4, p90=30262.5, min=501.9, max=87657.9
- bbox width px: mean=112.9, median=115.3; height px: mean=103.5, median=87.0
- relative area: mean=0.0546, median=0.0359
- COCO absolute-size buckets: {'large': 45, 'medium': 34, 'small': 8}

## 2. Per-run size metrics (from eval_test.json) & FP breakdown (B6)

| run | test AP | AP50 | AP75 | APs | APm | APl | conf_thr | TP | FP_bg | FP_dup | FP_loc | bestF1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v2_full_seed0 | 0.2506 | 0.5648 | 0.2016 | 0.1286 | 0.1404 | 0.3660 | 0.270 | 56 | 21 | 2 | 10 | 0.651 |
| v2_dcca_seed0 | 0.2831 | 0.6015 | 0.2636 | 0.0959 | 0.1503 | 0.4150 | 0.675 | 50 | 17 | 1 | 4 | 0.649 |
| v2_dcca_r03_seed2 | 0.2989 | 0.5920 | 0.2672 | 0.1526 | 0.1477 | 0.4410 | 0.550 | 53 | 19 | 1 | 14 | 0.635 |
| v2_mal_g05_seed1 | 0.2696 | 0.5999 | 0.2006 | 0.1394 | 0.1577 | 0.3984 | 0.815 | 51 | 10 | 0 | 7 | 0.667 |
| v2_dhf_attnres_nocoordatt_seed0 | 0.2737 | 0.5816 | 0.2123 | 0.1905 | 0.1667 | 0.3952 | 0.555 | 51 | 15 | 0 | 8 | 0.650 |

## 3. Definitions

- Confidence threshold: per-run best-F1 threshold from `eval_test.json` (unless overridden); TP/FP classification uses per-image greedy matching with IoU thresholds 0.5 / 0.3 (see JSON).
- Size buckets: COCO absolute area on original 512x512 images (small < 1024 px^2, medium < 9216 px^2, large >= 9216 px^2).
- Negative test images are included; predictions on them contribute background/duplicate FPs.
