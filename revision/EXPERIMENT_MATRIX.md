# 实验矩阵（paper_v2，已落地）

> 对应审稿意见：R1-4 / R2-9 / R3-7（消融归因）、R1-7 / R3-4（gamma 敏感性）、
> R1-6 / R3-3（DCCA 频率掩码）、B4（速度协议）、B7（尺寸分组）。
> 所有配置在 `DEIM-main/configs/paper_v2/`（由 `scripts/make_paper_v2_configs.py` 生成，
> 只增不改），全部通过 `experiments/queue.yaml` + `pipeline/run_queue.py` 提交并自动登记
> `experiments/registry.csv` / `experiments/runs/<run_id>/`。

## 0. 统一协议（已冻结）

- 数据：`VMamba/imagedata/clean_split_v2`（见 `revision/data_audit.md`，seed=42，按原图分组 +
  md5/pHash64≤4 去重 + 按来源分层 8:1:1；train 593 组 / 1611 图像（593 原图 + 1018 增强），
  val 74 原图，test 74 原图；跨子集重叠 = 0，val/test 增强图 = 0）。
- 初始化：`pretrained: False`（沿用投稿稿），`freeze_norm: True`，`freeze_at: -1`。
- 冻结：每份配置显式写统一 `freeze:` 块
  （`trainable_modules: []`, `frozen_modules: []`, `freeze_bn_stats: true`），即全部浮点参数可训练，
  backbone BN 统计由 `freeze_norm` 冻结；smoke 验证 48,014,104 / 48,014,104 可训练。
- 训练：150 epoch，batch 8，512×512，AdamW lr 2e-4，flatcosine（warmup_iter 8000, flat_epoch 140,
  no_aug_epoch 20），EMA 0.9999，AMP；所有行一致。
- 选模与评估：训练按 val 选 `best_stg1/best_stg2`；最终测试只通过
  `tools/eval_unified.py --split test` 一次性评估，结果写 `experiments/runs/<id>/eval_test.json`。
- 单次 150 epoch 预计约 4.2 小时（smoke 1 epoch = 100.8 s，RTX 5070 12GB，串行）。

## 1. 消融矩阵（A4）

| 编号 | run_id | DHF | DCCA | MAL | CoordAtt | 配置 | 状态 |
|---|---|---|---|---|---|---|---|
| M0 | `v2_base_seed0/1/2` | - | - | - | - | `v2_base_seed{0,1,2}.yml` | queued |
| M1 | `v2_dhf_seed0` | √ | - | - | √(内嵌) | `v2_dhf_seed0.yml` | queued |
| M2 | `v2_dcca_seed0/1/2` | - | √ | - | - | `v2_dcca_seed{0,1,2}.yml` | queued |
| M3 | `v2_mal_seed0` | - | - | √ | - | `v2_mal_seed0.yml` | queued |
| M4 | `v2_dhf_dcca_seed0` | √ | √ | - | √(内嵌) | `v2_dhf_dcca_seed0.yml` | queued |
| M5 | `v2_dhf_mal_seed0` | √ | - | √ | √(内嵌) | `v2_dhf_mal_seed0.yml` | queued |
| M6 | `v2_dcca_mal_seed0` | - | √ | √ | - | `v2_dcca_mal_seed0.yml` | queued |
| M7 | `v2_full_seed0/1/2` | √ | √ | √ | √(内嵌) | `v2_full_seed{0,1,2}.yml` | queued |

参数规模（构建校验）：base 43.66M，DHF 44.99M，DCCA 46.68M，full 48.01M。

## 2. CoordAtt 与 DHF 拆分（A5 / R2-9）

| 编号 | run_id | Backbone | 说明 |
|---|---|---|---|
| C0 | `v2_dcca_mal_seed0` | PResNet | DCCA+MAL，无 DHF/CoordAtt（=M6） |
| C1 | `v2_coordatt_only_seed0` | PResNet_dense (dense_stages=[], coordatt_stages=[4,5]) | 仅 CoordAtt（9 个 CoordAtt 模块），DCCA+MAL 固定 |
| C2 | `v2_dhf_nocoordatt_seed0` | PResNet_dense (dense_stages=[4,5], dense_use_coordatt=False) | 仅 DHF（无 CoordAtt），DCCA+MAL 固定 |
| C3 | `v2_full_seed0` | PResNet_dense (dense_stages=[4,5], dense_use_coordatt=True) | CoordAtt+DHF（=M7） |

## 3. MAL gamma 敏感性（B3 / R1-7 / R3-4）

- 固定 MAL-only 配置（`v2_mal_seed0` 为 gamma=2.0），网格 gamma ∈ {0.5, 1.0, 1.5, 2.0, 2.5, 3.0}：
  `v2_mal_g05_seed0`, `v2_mal_g10_seed0`, `v2_mal_g15_seed0`, `v2_mal_seed0`, `v2_mal_g25_seed0`,
  `v2_mal_g30_seed0`。
- gamma=1.0 作为参照（注意与原 VFL 的权重形式仍有差异，论文中需说明）。

## 4. DCCA 频率掩码敏感性（B2 / R1-6 / R3-3）

- 固定 DCCA-only 配置（`v2_dcca_seed0` 为 ratio=(0.20,0.20)），另补 `v2_dcca_r01_seed0` (0.10)
  与 `v2_dcca_r03_seed0` (0.30)；C3/C4 默认同阈值。
- 代码细节：`HS3_HybridEncoder` 新增 `use_dcca` / `dcca_ratio` 开关，默认行为不变。

## 5. 速度/复杂度测量协议（B4 / R1-8 / R3-6）

- 硬件：RTX 5070 12GB（WSL2），输入 512×512，batch=1，FP32，warm-up + 多轮均值±标准差；
  明确是否含预处理/后处理；报告 Params / FLOPs / 显存 / FPS。脚本待补（Phase 2 后续）。

## 6. 尺寸分组与误检分析（B6/B7）

- 小/中/大目标 AP/AR 已包含在 COCO 12 指标中（`tools/eval_unified.py` 输出 APs/APm/APl、
  ARs/ARm/ARl），无需额外训练。
- 误检分析基于统一 test 预测、固定阈值与匹配规则，输出分类统计与困难负样本示例（后续）。

## 7. 火焰专用方法对比（B5 / R1-9 / R2-3）

- 候选：IFS-DETR、FTA-DETR、YOLOv9-CBM；优先同划分同协议复现，否则引用原文数值并注明协议差异。

## 8. 运行队列与冒烟结果

- 主队列：`experiments/queue.yaml`（23 个 run，按 Round 1 core → Round 2 controls →
  Round 3 seeds → Round 4 gamma → Round 5 DCCA ratio 排序）。
- 冒烟队列：`experiments/queue_smoke.yaml`（1 epoch，`smoke_v2_full_seed0_1ep`）。
  已完成：`status=done`，1 epoch 100.8 s，freeze_summary 显示 48,014,104/48,014,104 可训练，
  `experiments/runs/smoke_v2_full_seed0_1ep/result.json` 正常写入，registry 自动更新。

## 9. 2026-12-19 进度与单 seed 初步结果（待多 seed 确认）

- 已完成 10/23 个 run（Round 1 全部 8 组合 + Round 2 两个控制组），`v2_base_seed1`
  运行中（约 epoch 54/150）；后续：其余 5 个 seed run → 5 个 gamma → 2 个 DCCA ratio。
- 结果均来自 `experiments/registry.csv` / `experiments/runs/<id>/result.json`（val best）：

| run | AP | AP50 | AP75 | AR100 | best_ep |
|---|---:|---:|---:|---:|---:|
| v2_base_seed0 | 0.2672 | 0.5467 | 0.2290 | 0.5459 | 130 |
| v2_dhf_seed0 | 0.2873 | 0.5907 | 0.2686 | 0.5592 | 57 |
| v2_dcca_seed0 | 0.2664 | 0.6190 | 0.1937 | 0.5602 | 46 |
| v2_mal_seed0 | 0.2696 | 0.5817 | 0.2021 | 0.5490 | 139 |
| v2_dhf_dcca_seed0 | 0.2891 | 0.6187 | 0.2160 | 0.5194 | 133 |
| v2_dhf_mal_seed0 | 0.2765 | 0.6084 | 0.2164 | 0.5265 | 102 |
| v2_dcca_mal_seed0 (C0) | 0.2903 | 0.5915 | 0.2640 | 0.5888 | 44 |
| v2_full_seed0 (C3) | 0.2810 | 0.6267 | 0.2119 | 0.5765 | 134 |
| v2_coordatt_only_seed0 (C1) | 0.2986 | 0.6287 | 0.2284 | 0.5398 | 131 |
| v2_dhf_nocoordatt_seed0 (C2) | 0.2680 | 0.5716 | 0.2260 | 0.5704 | 49 |

- **初步观察（仅 seed0，禁止作为最终结论）**：
  - A5 控制组：相对 C0=`v2_dcca_mal_seed0`(0.2903)，C1 仅加 CoordAtt → 0.2986 (+0.0084)；
    C2 DHF 无 CoordAtt → 0.2680 (−0.0222)；C3 full → 0.2810 (−0.0093)。
    `v2_dhf_nocoordatt_seed0` 相对 base 仅 +0.0008 AP，而 `v2_dhf_seed0` 相对 base
    +0.0201 AP：目前证据指向 **DHF 本身几乎无贡献，DHF-only 的增益主要来自内嵌 CoordAtt**，
    且加 DHF 甚至可能负收益（需多 seed/后续确认）。
  - DCCA-only：AP 0.2664 ≈ base，但 AP50 0.6190 (+0.0723)、AP75 0.1937 (−0.0353)，
    best_ep 提前到 46（base 130）→ 更像 AP50/AP75 权衡与早峰/过拟合，而非均匀 mAP 提升。
  - MAL-only：AP +0.0024，AP50 +0.0350，AP75 −0.0269；方向与"质量/阈值权衡"假设一致
    （待 gamma sweep 与最小改动 MAL pilot 验证）。
  - 多数 run 的 best_epoch 落在 44–57 或 130–139 两簇，74 张 val 上单次最大值的
    选择偏差/噪声不可忽视；需要 3 seeds mean±std 与后续 test 一次性评估。
  - 当前无任何 test 评估结果；不要用 val 数字替代 test，也不要把旧 57.3/60.6 与新数字混比。

## 10. DHF 快速改进 pilot（AttnRes 风格深度注意力 + replace memory）

- 详见 `revision/DHF_REDESIGN.md`（调研对比、公式、代码改动、判读标准）。
- 代码：`PResNet_dense.py` 新增 `AttnResHistoryFusion`（每 block 可学习 query +
  无参数 RMSNorm key + 逐像素 depth softmax + 零初始化 1×1 残差投影，初始精确恒等），
  并新增 `dense_memory_mode: replace`（用融合 memory 替换原 C_m 切片，不增通道/参数）；
  默认旧行为（conv/concat）不变。
- 配置文件（只增不改）：
  - `DEIM-main/configs/paper_v2/v2_dhf_attnres_nocoordatt_seed0.yml`
  - `DEIM-main/configs/paper_v2/v2_full_attnres_seed0.yml`
- 队列：`experiments/queue_pilot_attnres.yaml`（2 run；主队列结束后自动/手动执行；
  tmux `attnres_pilot_queue` 已设置等待 `paper_v2_queue` 结束后串行启动）。
- 对比：attnres-nocoordatt vs C0=`v2_dcca_mal_seed0` 与 C2=`v2_dhf_nocoordatt_seed0`；
  full-attnres vs `v2_full_seed0`。
- 本地验证（CPU）：模块/整网前向反向 OK，`identity_at_init=True`；
  参数量 attnres-nocoordatt 46,737,555（C0 46,683,730；旧 C2 47,850,946），
  full-attnres 46,854,579（旧 full 48,014,104）。

## 11. 2026-12-21：DHF idea discovery（全局调研 + 12 候选筛选）

- 报告：`idea-stage/IDEA_REPORT.md`（按 ARIS `idea-discovery` skill 的 Phase 1–2 范围执行；`/idea-discovery` 未安装到当前会话，源 skill 位于 `/home/wxb/aris_repo/skills/idea-discovery/SKILL.md`）。
- 核心结论：旧 `Conv_Channel_HistoryFusion2` 是静态 SE 通道门控 + 额外 concat 通道，clean_split_v2 下 DHF 无 CoordAtt ≈ base（0.2680 vs 0.2691）；需 input-dependent、去冗余、零初始化、无额外通道的深度聚合。
- 筛选后首选 3 个方向：
  1. **I1 Delta-AttnRes depth routing**（对 block 增量做逐像素 depth softmax + replace memory；对照 Delta Attention Residuals 2605.18855 / XAttnRes 2604.03297）；
  2. **I3 ConvGRU depth memory**（深度维递归门控状态，replace memory；对照视频 ConvGRU 系列）；
  3. **I2 AttnRes+replace**（已实现并在 `queue_pilot_attnres.yaml` 排队，待主队列结束自动运行）。
- 必补控制：I12 同参数量加宽/零历史对照；A5 的 C1/C2 已包含 CoordAtt 拆分。

## 12. 2026-12-21：主队列 22/23 完成，3-seed 与 gamma 结果

- 队列状态：主队列 22/23 done，最后 1 个 `v2_dcca_r03_seed0` 运行中（约 epoch 18/150）；
  `attnres_pilot_queue` 仍守候，主队列结束自动串行跑 2 个 AttnRes pilot。
- 3-seed 汇总（val best，见 `revision/results_summary.md`）：
  - base: 0.2691 ± 0.0026（0.2672/0.2721/0.2681）
  - DCCA-only: 0.2856 ± 0.0169（0.2664/0.2921/0.2983）；paired ΔAP vs base = −0.0008/+0.0201/+0.0302（均值 +0.0165，sd 0.0158）；AP50 稳定 +0.045（0.6153 vs 0.5703）
  - full: 0.2887 ± 0.0112（0.2810/0.3016/0.2836）；paired ΔAP vs base = +0.0138/+0.0295/+0.0155（均值 +0.0196，sd 0.0086，3 seeds 全正）
  - full vs DCCA mean：+0.0031（不显著）；DCCA 的 seed0（best_ep46）为低值离群点，seed 方差大
- 控制/单 seed：
  - `v2_dhf_nocoordatt_seed0` 0.2680 ≈ base mean 0.2691（DHF 本身仍无证据）
  - `v2_coordatt_only_seed0` 0.2986（单 seed 最高，需重复）
  - `v2_dcca_mal_seed0` 0.2903；`v2_dhf_seed0` 0.2873（内含 CoordAtt）；`v2_dhf_dcca_seed0` 0.2891；`v2_dhf_mal_seed0` 0.2765；`v2_mal_seed0` 0.2696（≈base）
- MAL gamma sweep（各 1 seed，仅能看方向）：
  - g=0.5: AP 0.2932 / AP50 0.6431 / AP75 0.2355（best_ep 46）
  - g=1.0: 0.2598 / 0.5502 / 0.2217（best_ep 34）
  - g=1.5: 0.2781 / 0.5813 / 0.2632（best_ep 42）
  - g=2.0: 0.2696 / 0.5817 / 0.2021（best_ep 139）
  - g=2.5: 0.2563 / 0.5310 / 0.2258（best_ep 142）
  - g=3.0: 0.2598 / 0.5668 / 0.2265（best_ep 131）
  - 非单调、且 best_epoch 呈 34–46 与 131–142 两簇（早峰/晚期峰值），单 seed 下无法判定最优 γ；
    γ=2.0 时 MAL-only ≈ base。需要多 seed 或固定评估策略复核。
- DCCA ratio（seed0）：r=0.10 → AP 0.2774（best_ep136）；r=0.20（`v2_dcca_seed0`）0.2664（best_ep46）；r=0.30 运行中。尚无趋势结论。
- 未做任何 test 评估；旧 57.3/60.6 与新 val 数字不可混比。

## 13. 2026-12-24/25：确认实验（Phase B）完成结果与 val/test 对比

- 确认队列 `experiments/queue_confirm.yaml` 8 runs 全部完成：AttnRes 无 CoordAtt seeds1/2；MAL γ=0.5 seeds1/2；MAL γ=2.0 seeds1/2；DCCA r=0.30 seeds1/2。统一 val/test 评估全部完成（`revision/paper_v2_results.csv` 34 行；33 done run + 1 failed 原 r03 已由 retry 覆盖）。详见 `revision/results_summary.md` 的 Confirmation round 表。
- 关键结果：
  - DCCA r=0.30 3-seed val 0.2996±0.0073（最高），test 0.2777±0.0196，与 r=0.20（val 0.2856±0.0169 / test 0.2754±0.0126）test 相近；r=0.10 单 seed val 0.2774。
  - MAL γ=0.5 3-seed val 0.2935±0.0023（明显高于 γ=2.0 的 0.2799±0.0114），但 test 0.2589±0.0122 与 γ=2.0 的 0.2639±0.0133 接近/略低；**不能只凭 val 宣称 γ=0.5 在所有指标上胜出**。
  - AttnRes 无 CoordAtt 3-seed val 0.2869±0.0092 / test 0.2519±0.0212，与 C0/老 full 无显著净优势；`full_attnres` 单 seed val 0.2742/test 0.2501 更差。结构审计见 `revision/ATTNRES_DESIGN_AUDIT.md`（D1–D10 缺陷）。
  - full old（DHF conv + CoordAtt + DCCA r0.2 + MAL γ2.0）3-seed val 0.2887±0.0112 / test 0.2574±0.0144。
- B4/B6/B7 产物：
  - `revision/benchmark_speed_fp32.json`（及 fp16 完成后 `benchmark_speed_fp16.json`）：512×512、batch=1、warmup 50、timed 200、FP32/AMP；base 42.85M/81.28G/83.1 FPS；DCCA 45.88M/93.46G/68.1 FPS；full 47.21M/94.62G/56.5 FPS；DHF(conv) 44.18M/82.45G/65.1 FPS；AttnRes 45.93M/93.51G/64.6 FPS（均为 deploy 模型参数）。
  - `revision/clean_test_report.md` / `clean_test_summary.json`（`tools/analysis/clean_test_report.py`）：GT test 74 图/87 实例/11 负样本；bbox 面积均值 14320 px²、中位数 9410；COCO 绝对面积分组 small=8/medium=34/large=45（说明“小目标主导”依赖相对面积定义，需按新统计改写图 7）；按每 run best-F1 阈值的 FP 分解（例如 full_seed0 在 thr=0.27: TP56/FP_bg21/FP_dup2/FP_loc10；dcca_seed0 thr=0.675: TP50/FB17/dup1/loc4）与 top FP 示例在 JSON 中。
