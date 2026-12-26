# 论文方法/实验口径技术规范（供后续转投稿改写使用）

> 日期：2026-12-26
> 用途：统一记录当前代码实际实现、变量定义、公式、超参数与评估协议，替代旧稿中
> 不完整/不一致的描述。所有条目均对应可核验代码与运行结果；旧稿数字和旧泄漏划分
> 结果不再作为依据。用户已确认**后续转投**，本轮不写 31 条逐条 response letter。

## 1. 总体框架与训练协议

- 检测框架：`DEIM-main`（D-FINE/DEIM 风格 RT-DETR 变体），backbone `PResNet`/`PResNet_dense`，
  encoder `HS3_HybridEncoder`（`version: rt_detrv2`），decoder `DFINETransformer`，
  criterion `DEIMCriterion`，postprocessor `PostProcessor`，`num_classes=1`。
- 数据：`clean_split_v2`（`scripts/build_clean_split.py`；按原图 stem 归并 `_aug_*`、md5 去重、
  8×8 pHash64 Hamming≤4 合并、按来源分层 8:1:1、seed=42）：
  - train：593 组 / 1611 图（593 原图 + 1018 增强）/ 2343 实例 / 84 无标注负样本
  - val：74 原图 / 98 实例 / 15 负样本
  - test：74 原图 / 87 实例 / 11 负样本
  - 完整性：跨子集同源组 0、跨子集 md5 重复 0、val/test 增强图 0。
- 训练：`pretrained: False`、`freeze_at: -1`（backbone 参数全可训练）、`freeze_norm: True`
  （backbone BN 替换为 FrozenBatchNorm2d），顶层显式 `freeze:` 统一为
  `trainable_modules: []`, `frozen_modules: []`, `freeze_bn_stats: true`；
  AdamW base lr 2e-4（backbone 非 norm 2e-4、norm/bn 1e-4），weight_decay 1e-4，clip 0.1；
  batch 8，输入 512×512，150 epoch，EMA decay 0.9999 warmup 2000，flatcosine
  （warmup_iter 8000 ≈ 40 epoch，flat_epoch 140，no_aug_epoch 20）。
- **实际数值精度**：`train.py` 的 `--use-amp` 为 `store_true` 默认 False，会覆盖 YAML
  `use_amp: True`；因此所有已完成的 paper_v2 训练实际为 **FP32（无 GradScaler）**，
  评估 `eval_unified.py` 默认亦为 FP32；后续文档/稿件应如实写 FP32 训练。
- 选模/评估：训练每 epoch 用 val 选 `best_stg1/best_stg2`（外层 epoch >= stop_epoch=130
  存 best_stg2）；test 在模型确定后由 `tools/eval_unified.py --split test` 一次性评估
  （已有结果见 `experiments/runs/*/eval_test.json`；新确认性主张需另建未见场景测试，不得
  用已看过的 test 选型）。全部实验通过 `paper_v2/` 配置 + `experiments/queue*.yaml` +
  `pipeline/run_queue.py` 提交并进 registry。

## 2. DHF（跨残差块/跨深度历史特征融合，旧版实现）

> 注意：DHF 是同一 stage 内跨残差块/跨深度的特征聚合，**不是视频时序**；输入为单帧。

### 2.1 旧版 `Conv_Channel_HistoryFusion2`（现有主队列使用的版本）

- 启用位置：`PResNet_dense` 的 `dense_stages={4,5}`（`res_layers.2/.3`，stride16/32；
  stage4 6 blocks→5 个融合模块，stage5 3 blocks→2 个融合模块，共 7 个）。
- `DenseMemoryAllocator`：从 `branch2b`（3×3 卷积）输出取最后
  `C_m=round(0.25*width)` 通道（stage4 C_m=64，stage5 C_m=128；`memory_groups=4` 仅用于对齐）；
  候选 memory 切片记 `m_i = Slice_mem(F_i)`；历史 buffer 为预分配 `(n_blocks,B,C_m,H,W)`，
  每个 block 将原始 `m_i` 写入槽位 i（`⊕` 即写入 buffer；无固定时间窗口、无 detach）。
- 融合器（旧、`dense_fusion_mode='conv'`）：将候选 `[current_mem, mem_0..mem_{i-1}]` 沿通道
  concat 为 `X∈R^{B×(T·C_m)×H×W}` -->
  `z = GAP(X)` → `LayerNorm(z)` → `Linear(C_max, max(16, C_max//8))` → ReLU →
  `Linear(…, C_max)` → Sigmoid 得 `α`；`X' = (1+α)⊙X`（残差门控）→
  `1×1 Conv(C_max→C_m)` → ReLU 得 `fused_mem`。
- 接入：`concat` 模式下 `out = cat([branch2b_out, fused_mem])`（width→width+C_m，
  额外参数约 +1.17M）；可选 `CoordAtt(width+C_m)`；`branch2c` 1×1 expand；
  残差相加。旧版 full 配置（DHF+CoordAtt+DCCA r=0.2+MAL γ=2）参数约 48.01M。
- 控制开关（新配置）：`dense_use_coordatt: false` 可去掉 CoordAtt；`coordatt_stages:[4,5]`
  可单独加 CoordAtt；`dense_memory_mode: replace` 用融合 memory 替换最后 C_m 通道，
  不增加 concat 容量。
- **实验结论**：clean_split_v2 下旧 DHF 无 CoordAtt 与 base 基本持平（val 0.2680 vs
  base 3-seed 0.2691），CoordAtt-only 单 seed 0.2986；旧 DHF 本身≈无效，见
  `revision/results_summary.md`、`revision/REVIEW_COMPLIANCE_AUDIT.md`。

### 2.2 AttnRes 改进版本（v1/v2，pilot，负结果）

- `AttnResHistoryFusion` v1：每 block 一个可学习 query（初值 0），候选
  `[current_mem, mem_0..]` 的值 `v_t`，逐像素通道 RMSNorm 得 key，`logit_t = <q,k_t>/√C_m`，
  depth softmax 得 `α_t(p)`，`mix=Σ α_t v_t`，`out=current_mem+Conv1×1_{zero-init}(mix)`。
- P0 诊断：7 个融合模块 normalized entropy≈1.0000、mean max α≈1/T → 退化为均匀历史平均。
- v2：凸组合 + scalar gate `out = current_mem + σ(g)·(mix−current_mem)`，去掉 1×1 与
  1/√C_m 缩放，query/gate wd=0；v2 结果 val AP 0.2637，诊断仍近均匀（stage4 entropy
  0.9998–0.9999，stage5 0.931–0.953）。结论：需改用 delta/中心化候选或 ConvGRU 等，
  当前不作为论文主贡献；详见 `revision/ATTNRES_DESIGN_AUDIT.md`、
  `revision/attnres_alpha_diagnostics.md`、`revision/attnres_v2_alpha_diagnostics.md`。

## 3. DCCA（DCT 频域增强自注意力，代码 `HS3_HybridEncoder`）

- 位置：C3/C4 横向特征（`hfp_laterals`，两个独立实例；`DctSpatialInteraction_fft_SMSA`
  内部实际调用 `DctSpatialInteraction1`，名称中的 FFT/SMSA 是历史命名，实际用 DCT）。
- DCT：对每个通道独立计算 2D 正交 DCT（`torch_dct.dct_2d(x_fp32, norm='ortho')`），
  输入先转 FP32 计算再转回原 dtype；定义：
  - 归一化系数 `α_N(0)=√(1/N)`, `α_N(k)=√(2/N) (k>0)`；
  - 正变换 `F(u,v)=α_H(u)α_W(v) Σ_{x=0}^{H-1}Σ_{y=0}^{W-1} f(x,y) cos(π(2x+1)u/(2H)) cos(π(2y+1)v/(2W))`；
  - **逆变换（修正旧稿不完整式）**
    `f_HF(x,y)=Σ_{u=0}^{H-1}Σ_{v=0}^{W-1} α_H(u)α_W(v) F_HF(u,v) cos(π(2x+1)u/(2H)) cos(π(2y+1)v/(2W))`。
- 高频掩码：`M(u,v)=0 if u<⌊r_h H⌋ and v<⌊r_w W⌋ else 1`（左上角低频矩形置零，并非“删除
  r_h×r_w 比例的系数”）；默认 `r_h=r_w=0.20`，C3/C4 使用同一阈值；ratio 敏感性另跑
  r=0.10/0.20/0.30（r=0.30 3-seed val 0.2996±0.0073 / test 0.2777±0.0196；r=0.20 val
  0.2856±0.0169 / test 0.2754±0.0126）。
- 空间细节支路：`X_c = select2(X ⊙ IDCT(M⊙DCT(X)))`，`select2` = 两层 3×3 Conv +
  LeakyReLU(0.1)；通道注意力 `ChannelAttn = SCSAPlug(dim=256)._channel_self_attention`：
  7×7 avg pool → 1×1 pre → GroupNorm(1) → 1×1 Q/K/V → 空间 token 维 softmax（`QK^T/√d`）→
  1×1 proj → nearest 上采样。
- 最终输出：`Y = X + α_c·X_c + β_c·ChannelAttn(X_c)`，其中 `α_c=hf_gate_conv`、
  `β_c=hf_gate_attn` 为可学习标量 `nn.Parameter`，初值均为 0.5（无和为 1 约束，使用
  AdamW lr 2e-4 优化）。
- 说明：图 6 若用灰度图展示 DCT 仅为教学示意；实际模块逐通道作用于网络中间特征图，
  灰度图不参与模型计算。

## 4. MAL（Modified Adaptive Loss，代码 `deim_criterion.py::loss_labels_mal`）

- 对匈牙利匹配后的每个预测（单类）：
  - 目标 `y=1`（匹配正样本，质量 `q=IoU(pred,gt)`）：`L = -q^γ log p - (1-q^γ) log(1-p)`
  - 目标 `y=0`（背景）：`L = -p_detach^γ log(1-p)`（代码 `pred_score=sigmoid(logits).detach()` 后取 `^γ` 作权重）
  - 正样本权重为 `1`（`mal_alpha=None`，即移除 VFL 的 α 平衡项；配置里 `alpha:0.75`
    仅作用于 matcher/VFL 字段，不参与 MAL）。
- 梯度直觉（`z` 为 logit，`p=σ(z)`）：正样本 `∂L/∂z = p - q^γ`；由于 `0<q<1`、`γ>1` 时
  `q^γ<q`，低质量匹配的目标被降低，避免强行把分类分数推向低 IoU 框；负样本梯度
  ∝ `p^{γ+1}(1-p)` 量级随 `p` 缩小，抑制简单背景梯度。同一 γ 同时控制正样本目标指数与
  负样本权重；`γ=2.0` 为旧默认，sweep（单 seed）非单调，`γ=0.5` 3-seed val
  `0.2935±0.0023` vs `γ=2.0` `0.2799±0.0114`，但 test `0.2589±0.0122` vs `0.2639±0.0133`
  （AR100 更低），val/test 分歧需如实报告；不能声称 `γ=2.0` 最优或“无额外超参”（γ 本身是新超参）。

## 5. 评估协议与指标定义（统一脚本 `tools/eval_unified.py`）

- COCO 12 指标（`pycocotools` bbox，maxDets=100）：AP(mIoU=.50:.95)、AP50、AP75、APs/APm/APl、
  AR@1/10/100、ARs/ARm/ARl；COCO 面积定义为原图绝对面积：small<32² px²、medium<96² px²、large≥96²。
- `AR50`：单 IoU=0.50 的 COCO Average Recall，maxDets=100（`iouThrs=[0.5]` 的 stats[8]）；
  不是旧稿那个与 AP50 矛盾的“AR50”。
- P/R/F1：固定置信度阈值（历史默认 0.73；新模型建议同时报告 best-F1 阈值），逐图贪心匹配
  （score 降序，未匹配 GT 取最大 IoU，IoU≥0.5 为 TP）；**all-images-v2** 修正后包含所有
  图像（含负样本图）的误检；旧版未计负图的值存于 `prf_legacy_before_all_images_fix`，不得引用；
  COCO 指标不受该 bug 影响。
- 效率（`tools/benchmark_speed.py`）：RTX 5070、512×512、batch=1、FP32 与 FP16 AMP 两套、
  warmup 50、timed 200、`cuda.synchronize`、纯模型前向（不含预处理/后处理/NMS）；
  记录 deploy 模型 Params、calflops FLOPs、显存峰值、FPS mean±std 及协议元数据
  （`revision/benchmark_speed_fp32.json` / `_fp16.json`）。

## 6. 结果摘要（clean_split_v2，val 选模，COCO 指标；3-seed mean±std）

| 配置 | Val AP | Test AP | Test AP50 | Test AP75 |
|---|---|---|---|---|
| base | 0.2691±0.0026 | 0.2428±0.0299 | 0.5471±0.0195 | 0.2005±0.0417 |
| DCCA r=0.20 | 0.2856±0.0169 | 0.2754±0.0126 | 0.6014±0.0122 | 0.2276±0.0313 |
| DCCA r=0.30 | **0.2996±0.0073** | **0.2777±0.0196** | 0.5892±0.0208 | **0.2406±0.0252** |
| MAL γ=0.5 | 0.2935±0.0023 | 0.2589±0.0122 | 0.6073±0.0220 | 0.1819±0.0185 |
| MAL γ=2.0 | 0.2799±0.0114 | 0.2639±0.0133 | 0.5831±0.0366 | 0.2064±0.0199 |
| AttnRes v1 无 CoordAtt | 0.2869±0.0092 | 0.2519±0.0212 | 0.5487±0.0285 | 0.2017±0.0176 |
| 老 full（DHF conv+CoordAtt+DCCA r=.2+MAL γ2） | 0.2887±0.0112 | 0.2574±0.0144 | 0.5733±0.0081 | 0.2025±0.0211 |

其他单 seed 关键控制（val/test）：CoordAtt-only 0.2986/0.2584；DCCA+MAL（C0）0.2903/0.2589；
DHF 无 CoordAtt 0.2680/0.2693；DHF-only 含 CoordAtt 0.2873/0.2664；full AttnRes 0.2742/0.2501；
DCCA r=0.10 0.2774/0.2369；AttnRes v2 val-only 0.2637（未访问 test）。

## 7. 尺寸与误检分析要点（B6/B7）

- GT 尺寸：`revision/clean_test_report.md` + `revision/bbox_distribution_clean_split_v2.json`
  + `revision/figures/bbox_distribution_clean_split_v2.png`：
  clean_split_v2 原图 967 个框，绝对面积均值 15767 px²、中位数 8882；COCO 绝对桶
  small=110 / medium=385 / large=472；相对面积中位数 0.0339；二维相对分布峰值约
  log10(w)=-0.613（w/W≈0.244，约 125 px）、log10(h)=-0.659（h/H≈0.219，约 112 px）。
  旧稿“小目标主导”只在相对面积归一化/特定阈值下成立，按 COCO 绝对阈值大多数为中大目标；
  改写图 7 与“小目标提升”结论时必须明确采用哪种定义并给出分组 AP/Recall。
- 误检：`revision/clean_test_report.md/json`、`revision/figures/fp_examples_*.png`、
  `negative_test_images.png`；按每 run best-F1 阈值与显式匹配规则统计背景/重复/定位 FP
  与 top FP 示例；困难负样本（车灯/强光/电弧/反射/蒸汽等）需基于 `negative_test_images.png`
  与 FP 示例人工核验标注，当前数据集未提供这些场景标签，不能凭模型误检倒选负样本。

## 8. 仍需改写/核对项（对应审稿意见，转投前完成）

- R1-5/R2-2/R3-2：DHF 改名为跨残差块/跨深度历史聚合；使用本规范 §2 写清超参数与开销；
  旧 DHF 无独立贡献，转投稿需按新结果调整贡献点。
- R1-6/R3-3：使用 §3 完整 IDCT 公式、逐通道/掩码/ChannelAttn/α,β 细节与 ratio 表；
  图 6 说明灰度示意与特征图关系。
- R1-7/R3-4：使用 §4 梯度分析与 γ sweep（含 val/test 分歧），回应“减少超参”。
- R1-8/R3-6：使用 §5 效率协议与 benchmark JSON；论文 Speed 列改为 FPS 并写硬件/精度/batch。
- R1-11/R2-6/R2-8：使用 §7 误检/尺寸/attention 诊断重写文字与图 9/7；删除旧“双峰/离散选择/
  小目标主导”等无依据表述。
- R1-12/R2-1/R1-13/R3-5/R2-10：图 1 重绘、排版断词、公式 (1)-(13) 变量统一、
  核对 [25]/[27]/[31] 及全文引用、应用场景表述收敛——需在英文稿件定稿时逐项完成。
