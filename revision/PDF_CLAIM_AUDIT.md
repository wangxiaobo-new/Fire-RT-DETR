# 投稿 PDF 全文主张与实现/新结果核对（转投稿修订清单）

> 日期：2026-12-28
> 来源：`论文待改/MEAS-D-26-21771.pdf`（29 页，文本已抽取核对）与 `论文转pdf.docx`（中文稿），
> 对照当前代码/配置、`revision/METHOD_SPEC.md`、`revision/paper_v2_results.csv`、
> `revision/clean_test_report.md`、`revision/benchmark_speed_*.json`。
> 用途：后续转投稿时逐条替换；下列“新值”均可追溯到 `experiments/runs/<id>/eval_*.json`
> 或 `experiments/runs/<id>/result.json`。

## 1. 必须更正的协议/事实性表述

| 位置/旧文 | 实际实现/新事实 | 修订动作 |
|---|---|---|
| 4.2 节：“The model achieving the highest average precision on the test set is retained as the final model.” | `det_solver.py` 实际按 `val_dataloader` 选 `best_stg1/stg2`；test 仅在模型确定后一次性评估；已修 `eval_unified.py` 的负图 PRF bug（all-images-v2） | 改为 “selected by validation AP; test evaluated once after model selection”；删除 test 选模表述 |
| 4.2 节：“resized to 640×640 pixels” | paper_v2 全部配置 `eval_spatial_size: [512,512]`、数据/transform Resize 512（`clean_split_v2` 图像本身 512×512）；`tools/benchmark_speed.py` 也按 512×512 | 统一改为 **512×512**（或如另跑 640 需全矩阵重训/重测并说明） |
| 4.2 节：“AdamW optimizer ... initial learning rate of 1e-4, cosine annealing decay” | 配置为 AdamW base lr **2e-4**（backbone 非 norm 2e-4、norm/bn 1e-4），flatcosine（warmup_iter 8000 ≈40epoch, flat_epoch 140, no_aug_epoch 20），batch 8，150 epoch，EMA 0.9999，weight decay 1e-4，FP32（`--use-amp` 未传入） | 按 §2 实际配置重写实验设置；注明实际训练 FP32、clean_split_v2、pretrained=False、freeze_norm=True、显式 freeze 块 |
| 数据增强：“random horizontal flipping, color jittering, and Mosaic augmentation” | 当前 paper_v2 配置 transforms ops 为 `RandomPhotometricDistort p=0.1 + SanitizeBoundingBoxes + Resize 512 + ConvertPILImage + ConvertBoxes`；未列 RandomHorizontalFlip/Mosaic（policy 字段中的 Mosaic 等未列于 ops） | 核对实际 DataLoader/collate 是否应用 policy；按实际配置写清增强，删除与实现不符的 Mosaic/翻转描述 |
| 4.2 节/基线：“RT-DETR-ResNet-50 serves as the baseline” | 新 `base` 配置为 `PResNet` + `HS3_HybridEncoder(use_dcca=False)` + `DFINETransformer`（D-FINE/DEIM 风格 decoder），不是标准 RT-DETR 解码器；新 base 3-seed val 0.2691±0.0026 / test 0.2428±0.0299 | 明确 baseline 的完整组件（backbone/encoder/decoder/loss），不要把新 base 称为标准 RT-DETR；对比表需注明各方法 decoder/预训练差异 |
| 摘要/结论：“best F1-score 0.914 (precision 95.7%, Recall 87.4%)”、“AP@IoU=0.5 reaches 0.937” | 这些数字来自旧泄漏 test + `last.pth`（`outputs/Channel_memory_fuse3_MAL`）；clean_split_v2 下新模型 val/test AP 明显更低（见 §2），且旧 PRF 漏计负图 | **全部删除旧数字**，替换为 `revision/paper_v2_results.csv` 中 val-selected + test one-shot 的新值，并注明 FP32/all-images-v2/各自阈值 |
| 摘要/结论：“false-positive ... background 58%, duplicate 26% of false positives” | 旧 `error_breakdown_error_summary.json` 未记录分数阈值/匹配定义，且来自旧泄漏预测；新 `clean_test_report.md/json` 按每 run best-F1 阈值（all-images-v2）重算，例：`v2_full_seed0` thr=0.52 TP52/FP_bg14/FP_loc9/FP_dup1；`v2_dcca_r03_seed2` thr=0.55 TP53/FP_bg19/FP_loc14/FP_dup1 | 用新统计替换，写清阈值/样本/匹配规则/top FP 示例与负样本图；不再引用 58%/26% |
| 摘要/结论：“strong potential for real-time fire detection in urban, industrial, and forest scenarios” | 无城市/工业/森林独立测试集；clean_split_v2 仅 74 test 图/87 实例、按来源分层 | 收敛为“在所构建数据集上具有潜在应用价值”；明确未做跨场景独立验证 |
| 4.3.1 节：“Temporal Selectivity Analysis / historical time step / current frame / history frame” | DHF 是同一 stage 内**跨残差块/跨深度**聚合，输入单帧；旧 `Conv_Channel_HistoryFusion2` 是 GAP 条件通道门控+concat；新 AttnRes v1/v2 退化（P0 诊断见 `revision/ATTNRES_DESIGN_AUDIT.md`） | 统一改名为“跨残差块/跨深度历史融合”；删除“时序/帧/时间步”术语；按新结果重写该节（旧注意力热图/EGR 结论无效或仅作失败分析） |
| 4.3.1 节：“bimodal 0/1, discrete channel selection, EGR [0.49,0.51] >75%” | EGR 是 `100% − (0.49,0.51)` 区间比例，sigmoid 中值附近算术产物，不能证明二值选择；旧图 9 分布实际中心约 0.5（审稿人 2-6 已指出） | 删除“双峰/0-1 集中/离散选择”表述；改用实际分布（均值/方差/熵/阈值敏感性）并说明限制 |
| 4.1 节/图 7：“热力中心宽约 100×80 px，小目标主导” | `revision/bbox_distribution_clean_split_v2.json`：967 个原图框，绝对面积均值 15767 px²、中位数 8882；COCO 绝对桶 small=110/medium=385/large=472；相对分布峰值约 125×112 px（log10≈-0.61/-0.66）；相对面积中位数 0.034 | 明确“小目标”采用相对面积还是 COCO 绝对阈值；按新统计重写图 7 与文字，删除无依据的“小目标改善”结论或给出分组 APs/APm/APl 实测 |
| 表 2 消融 | 旧 0.573/0.604/0.605/0.606 及 AR50 0.921/0.950/0.944/0.924 不可复用（旧泄漏+混用 val/test/checkpoint；且未定义 AR50） | 替换为新 clean_split_v2 结果（§2），明确 val/test、seed 数、AR50 定义（IoU=0.5,maxDets=100）；旧 DHF 无 CoordAtt≈base、AttnRes v1/v2 无净收益，不能再写“三模块独立有效” |
| 表 3 对比 | 旧表 `Speed（%）` 实际是 FPS 量级；不同方法协议未统一（数据/预训练/分辨率/评估） | 用 `revision/benchmark_speed_fp32.json`/`_fp16.json` 的 FPS 与协议替换单位；对比方法注明协议/数据差异或同协议重跑（见 `FIRE_METHODS_COMPARISON.md`），不直接混用旧值 |
| 图 1 | 旧输入输出为 RT-DETR 原图马车示例 | 换成 clean_split_v2 火焰图及检测框/类别/置信度，标出 DHF/DCCA/MAL 与特征流 |
| 式(13) IDCT | 旧稿 IDCT 求和式缺少系数与余弦基 | 用 `revision/METHOD_SPEC.md` §3 的完整二维正交 DCT/IDCT 公式（含 α_H(u)α_W(v)、cos 项、求和上下限） |
| 式(1)-(7) 变量/符号 | 旧稿多处变量未定义 | 按 `METHOD_SPEC.md` 补全所有符号（m_i/Slice_mem/C_m/H_i/⊕/r_h,r_w/α,β/γ/q 等）并统一符号 |
| 参考文献 [25] | 正文称 Shinde et al.[25] 为“dual-backbone CNN and Swin Transformer”检测器；文献 [25] 实际标题为 “A dual track YOLO-based network with multi-scale feature fusion for fire and smoke detection” (Digital Signal Processing, 172, 105875, 2026) | 将正文描述改为与文献 [25] 一致（dual-track YOLO-based network + multi-scale feature fusion）；若确要引用 CNN+Swin 双骨干工作，需补正确文献，不得文不对题 |
| 参考文献 [31]（Method 段） | 该段用 [31] 指代 Attention Residuals；[31] 实际是 ViT (Dosovitskiy et al., ICLR 2021)，Attention Residuals 是 [27]（arXiv:2603.15031） | Method 段 [31] → [27]；全文扫查是否还有把 [31] 当 Attention Residuals 的引用；[27] 作者建议写 Kimi Team/Moonshot AI（核对 arXiv 作者列表） |
| 参考文献 [28] DenseFormer | 文中 [28] 标注 “Proc. ICLR, Vienna, Austria, 2024” | DenseFormer arXiv:2402.02622 发表于 NeurIPS 2024（需核对官方 proceedings），修正 venue/year；其余 [20]/[22] 卷期页码建议逐条按 DOI 核对 |
| 图表/排版/断词 | 审稿人 2-1 指出英文单词断行拆分、表格单位/图题问题 | 定稿前用 LaTeX/期刊模板重新编译，检查 `\-` 连字符、表格单位/FPS、图题表题不重复、变量斜体/正体、参考文献格式统一 |

## 2. 可替换的新结果（详见 `revision/paper_v2_results.csv`、`revision/results_summary.md`）

- clean_split_v2：train 593 组/1611 图（593 原图+1018 增强），val 74 原图/98 实例/15 负样本，
  test 74 原图/87 实例/11 负样本；跨子集重叠=0。
- 3-seed mean±std（COCO 指标；all-images-v2 PRF 单独在 eval JSON 中）：
  - base：val 0.2691±0.0026 / test 0.2428±0.0299（AP50 0.5471，AP75 0.2005）
  - DCCA r=0.20：val 0.2856±0.0169 / test 0.2754±0.0126（AP50 0.6014，AP75 0.2276）
  - DCCA r=0.30：val 0.2996±0.0073 / test 0.2777±0.0196（AP50 0.5892，AP75 0.2406）
  - MAL γ=0.5：val 0.2935±0.0023 / test 0.2589±0.0122（test AR100 0.5410）
  - MAL γ=2.0：val 0.2799±0.0114 / test 0.2639±0.0133（test AR100 0.6046）
  - AttnRes v1 无 CoordAtt：val 0.2869±0.0092 / test 0.2519±0.0212
  - 老 full（DHF conv + CoordAtt + DCCA r=.20 + MAL γ2.0）：val 0.2887±0.0112 / test 0.2574±0.0144
  - 单 seed 控制：CoordAtt-only val 0.2986/test 0.2584；DCCA+MAL(C0) 0.2903/0.2589；DHF 无 CoordAtt 0.2680/0.2693；DHF-only（含 CoordAtt）0.2873/0.2664；full_attnres 0.2742/0.2501；AttnRes v2 val-only 0.2637（未访问 test）
- 关键结论表述（转投稿必须按此写）：
  1. 旧稿数字受旧划分泄漏/产物混用影响不可复用；
  2. 旧 DHF 本身≈无效，DHF-only 增益主要来自 CoordAtt 与额外 concat 容量（控制实验 C1/C2/C3 证据）；
  3. DCCA 有稳定正信号（尤其 r=0.30 val / r=0.20–0.30 test），但主要是 AP50/匹配改善，AP75 混合；
  4. MAL γ=0.5 val 更好但 test 与 γ=2.0 接近/略低，且 AR100 需并列报告；
  5. AttnRes v1/v2 未产生净收益（P0 诊断熵≈1 均匀，见 `ATTNRES_DESIGN_AUDIT.md`）；
  6. 如转投稿仍要保留“三模块”叙事，需重新定义/裁剪贡献并把 DHF 的负结果如实处理；否则建议以 DCCA+MAL/评估协议修正为主线（由作者决定投稿策略）。

## 3. 新资源索引

- 方法/评估规范：`revision/METHOD_SPEC.md`
- 数据审计/划分：`revision/data_audit.md`、`revision/data_split_v2_manifest.json`
- 全部结果：`revision/paper_v2_results.csv`、`revision/results_summary.md`
- 新图：`revision/figures/{bbox_distribution_clean_split_v2,fp_examples_v2_full_seed0,fp_examples_v2_dcca_r03_seed2,negative_test_images}.png`
- 效率：`revision/benchmark_speed_fp32.json`、`revision/benchmark_speed_fp16.json`
- 误检/尺寸：`revision/clean_test_report.md/json`、`revision/bbox_distribution_clean_split_v2.json`
- DHF 审计与新负结果：`revision/ATTNRES_DESIGN_AUDIT.md`、`attnres_alpha_diagnostics.md/json`、`attnres_v2_alpha_diagnostics.md/json`
- 火焰专用方法调研：`revision/FIRE_METHODS_COMPARISON.md`
