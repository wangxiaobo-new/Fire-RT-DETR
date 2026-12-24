# 模块无效时的根因诊断与文献/源码核验协议

> 用途：当 A4/A5 消融显示 DHF / DCCA / MAL 在 clean_split_v2 + paper_v2 协议下
> **无效、负收益或收益落在噪声内**时，按本文件自主执行诊断、查文献/源码、提出
> 可证伪的修正实验；不得直接编造结论或把负结果写成正结果。
> 对应审稿意见：R1-1/4/5/6/7/8/13，R2-2/5/6/8/9，R3-1/2/3/4/7。

## 0. 自主触发规则（给后续 agent）

1. **触发条件**（满足任一）：
   - 核心消融 `M0 base` 与模块行（M1–M7）的 `best_val_AP` 差异 < 同配置 seed 波动
     （先算 base/DCCA/full 的 3 seed 标准差，作为噪声带）；
   - 某模块相对对照为明显负收益（例如 <-0.5 AP 且跨 seed 一致）；
   - 组合模型收益不能由单模块叠加解释（交互异常）；
   - 训练不稳定/NaN/某模块梯度/参数量与预期不符。
2. **自主动作**（无需用户逐步确认，但必须留痕）：
   - 收集 `experiments/registry.csv` 与 `experiments/runs/<id>/result.json` 的证据，
     写 `revision/FAILURE_DIAGNOSIS_REPORT.md`（结论、证据路径、下一步）；
   - 需要文献/查新时调用已安装技能：`/research-lit`、`/novelty-check`、
     `/web-debug-search`（GitHub/Issue/中文社区）、`/arxiv`、`/semantic-scholar`、
     `/openalex`、`/deepxiv`；需要方法论审查用 `/research-review`、`/experiment-audit`、
     `/result-to-claim`、`/kill-argument`；
   - 新的验证实验写进 `revision/EXPERIMENT_MATRIX.md` 并用 `pipeline/run_queue.py`
     排队；**单卡 12GB 必须串行**，不要在现有 `paper_v2_queue` 运行期间另起训练；
   - 更新 `revision/REVISION_PLAN.md` 状态与证据；git 小步 commit。
3. **禁止**：
   - 未做诊断就把"无效"写成"有效/略有提升"；
   - 用 val 之外的数据选模型或看 test；
   - 修改旧配置/旧输出；新实验必须在 `DEIM-main/configs/paper_v2/` 新建配置。

## 1. 通用第一步：先排除"测量/协议问题"（成本最低，优先级最高）

在任何机制解释之前，先确认以下 6 条；这些问题会造成"看起来无效"的假象：

1. **噪声底**：clean_split_v2 的 val/test 只有 74 张/98 实例与 74 张/87 实例。
   小样本检测的 seed 方差可能达到 1–2 mAP 量级（参考 NEU-DET 统计审计：
   1797 张、6 类，3 seed 的 mAP50 标准差约 0.0127，5-fold 约 0.0271——
   我们的验证/测试集更小，噪声只会更大）。**先算 seed 均值±标准差**，
   单位 ΔAP < 1×SD 只能写"未观察到可靠差异/在噪声范围内"，而非"模块无效"。
   - 现有队列只有 base / DCCA / full 三行各 3 seeds；DHF-only、MAL-only、
     各组合与 A5 控制组仍为 1 seed，只能看方向，不能下强结论。
2. **配置开关是否真的只改目标模块**：对照 `v2_base` vs `v2_dhf` vs `v2_dcca` vs
   `v2_mal` 的 `config.resolved.yml`；用参数量/模块数比对（已有：base 43.66M、
   DHF-only 44.99M、DCCA-only 46.68M、full 48.01M）。注意 M1/DHF-only **内嵌
   CoordAtt**，必须等 A5 的 C1/C2/C3 控制组区分 CoordAtt 与 DHF 的贡献。
3. **评估方式一致**：训练期 best 按 val 选；test 只在最终统一评估。旧
   `outputs/*/log.txt` 的 `test_coco_eval_bbox` 是 val 名，不能与 test 数字混比。
4. **优化/环境一致**：所有 paper_v2 行都 `pretrained=False`、from-scratch、
   150 epoch、batch 8、512×512、AMP、统一 freeze 记录；确认没有某行漏改 lr/batch。
5. **训练是否收敛/欠拟合**：查看各 run 的 loss 曲线与 best epoch（是否在后段；
   EMA 是否生效）；如果 best 出现在很晚并且 val AP 仍在爬升，说明 150 epoch
   from-scratch 对额外模块不公平，差异可能来自收敛速度而非容量。
6. **checkpoint/日志对应**：确认 `eval_unified.py` 用的是
   `best_stg2.pth` 而非 `last.pth`；旧审计已证明旧图来自 `last.pth` + test，
   旧表（57.3→60.4→60.5→60.6）在 clean 协议下可能整体不成立——若 new base
   就已经接近旧 60.4，说明旧"增益"是协议/产物混用造成的，不是模块真实贡献。

## 2. DHF（Dense History Fusion）失效时的根因诊断

### 2.1 实现事实（已核对源码，`DEIM-main/engine/backbone/PResNet_dense.py`）

- 只在 `dense_stages: {4,5}`（`res_layers.2/.3`，即 C3/C4，stride 16/32）
  启用 `DenseBlocks`：stage4 6 blocks→5 个融合，stage5 3 blocks→2 个融合，共 7 个。
- 每个 `DenseMemoryBottleNeck`：
  `branch2a(1×1) → branch2b(3×3) → 取输出后 25% 通道为 mem_i（C_m=64/128）`
  → 把 `[current_mem, mem_0..mem_{i-1}]` 沿通道拼接送入
  `Conv_Channel_HistoryFusion2`：GAP → LayerNorm(C_used) →
  Linear(C_max,max(16,C_max//8)) → ReLU → Linear→C_max → Sigmoid →
  `fused = gate*feats + feats` → 1×1 Conv(C_max→C_m) → ReLU。
- `torch.cat([out, fused_mem], dim=1)`：主路径 `out` **保留全部 width 通道**，
  memory 支路再**额外拼接 C_m 通道** → `CoordAtt(width+C_m)`（当
  `dense_use_coordatt=True`）→ `branch2c(1×1)` → 残差加和。
- `dense_fusion_mode: conv` 下 `dense_tau` 不生效；`dense_history_detach=False`；
  无固定窗口（看全部历史）。
- 所有 paper_v2 行 `pretrained=False`、from-scratch、训练集 1611 张（593 原图 +
  1018 增强）。

### 2.2 为什么可能"不起作用"（按可能性排序，附可检验预测）

| 假设 | 机制 | 检验方式（低成本优先） |
|---|---|---|
| H1 静态通道门控≠有效的跨层选择 | `gate = sigmoid(MLP(GAP(cat)))` 是**输入无关的静态通道权重**（对每个样本同一个标量向量近似），且 `fused=gate*feats+feats` 非零初始化（sigmoid≈0.5），经 1×1 混合后相当于额外通道投影；并非 AttnRes 那种 input-dependent 跨层注意力。文献中 DenseFormer 的**静态标量深度权重**在 16 层模型上几乎零增益（AttnRes 报告 1.767 vs baseline 1.766；需要 input-dependent 权重才有增益）。 | 训练后检查 gate 分布是否几乎相同/接近常数；对比把 gate 改成 input-dependent（按空间或通道动态）或改为可学习标量残差 α（初始化 0）的短程 pilot；检查 memory 支路输出范数占比与主路径比值。 |
| H2 小数据 + from-scratch 过拟合/梯度稀释 | 新增 ~1.3M 参数（含 7 个 fusion + CoordAtt），在 1611 张图上从随机初始化训练；注意力/融合参数初始化差，文献显示 from-scratch 的注意力模块在中小数据上方差大甚至掉点（PAMI 图像增强敏感性研究；Small-sample DenseFormer 维度增大后 AUC 下降）。 | 看 train/val gap 与 best epoch；若过拟合：改小 `dense_memory_ratio`（0.125）、只启用一个 stage、加 dropout/weight decay，或固定骨干/预训练对照（**需全矩阵一致，不可只改实验组**）；检查梯度范数。 |
| H3 记忆支路只是"冗余通道容量" | `out` 已保留 mem_i 原通道，拼接又追加 fused_mem（125% width），分支2c 的额外容量可能学到与主路径高度相关特征；小数据下彼此抵消。 | 比较 DHF-only vs 同参数量"随机额外通道/普通 bottleneck 加宽"对照（论文/审稿可能质疑参数量不公平）；检查 mem_i 与 fused_mem 的余弦相似度；看 `fused_mem` 去掉后（identity/zero）差异。 |
| H4 位置/尺度不对 | 只在 stride 16/32 的 C3/C4 聚合；火焰小目标在 512 输入下到 stride 32 可能只剩 1–3 像素，历史跨 block 特征高度相关，融合收益小；早期高分辨率层反而更缺上下文。 | 单 stage 消融（dense_stages={4} vs {5}）或把 history 移到更浅 stage 做 pilot；按目标尺寸分组看 APs/APm/APl（`eval_unified.py` 已输出）——若只对大目标有效/无效，定位尺度问题。 |
| H5 CoordAtt 抢走归因 | M1/DHF-only 内嵌 CoordAtt（每 stage 的 Block0 + 每 block 共 9 个 CoordAtt）；旧表"加 DHF +0.1 mAP"可能是 CoordAtt 的功劳，真正 history fusion 无贡献。 | 等 A5 控制组：C0=`v2_dcca_mal_seed0`（无 CoordAtt/DHF）、C1=CoordAtt-only、C2=DHF no-CoordAtt、C3=full(DHF+CoordAtt)。比较 C2−C0 与 C1−C0。 |
| H6 初始化/尺度不稳定 | `fused = gate*feats + feats`（gate≈0.5→约 1.5×feats）接随机 1×1 降维 + ReLU，不是零初始化残差；from-scratch 早期会扰动特征、拖慢收敛。 | 看训练前 1–5 epoch loss 曲线；pilot：零初始化 `out_conv` 或把融合残差改为 `α*fused`（α init 0）；比较收敛速度。 |
| H7 纯噪声 | 74 张 val、98 实例；0.1–0.5 AP 差异在单 seed 下不可区分。 | 等 3 seeds；报告 mean±std 与逐 seed Δ；必要时追加关键行第 3 seed（队列 Round 3 已含 base/dcca/full）。 |

### 2.3 相关文献/源码（调研线索，引用前需核对原文）

- DenseFormer (arXiv:2402.02622)，官方代码 <https://github.com/epfml/DenseFormer>；
  AttnRes 消融显示其静态深度权重几乎无增益、input-dependent 权重才有效。
- Attention Residuals（Kimi/Moonshot，2026，arXiv:2603.15031），代码
  <https://github.com/MoonshotAI/Attention-Residuals>；Block AttnRes 在深层大模型
  预训练上有效（1.4T tokens）——与"小数据 from-scratch 检测器"条件差异极大。
- Small-sample 医学 DenseFormer-MoE：86M 参数仅 +1.7 ACC / +0.002 AUC，
  5 blocks 时边际收益递减；样本偏置/过拟合是作者给出的解释。
- 小数据检测插件模块统计审计（NEU-DET，2026，<https://zenodo.org/records/24012969>）：
  3 seed mAP50 标准差 0.0127，ECA/attention 改动可为负且不显著。
- 自训练 vs 预训练注意力敏感性（PAMI）：from-scratch 下 SE/self-attention
  在部分数据集掉点，方差不稳定。

### 2.4 若确认无效后的候选改进（先 pilot，不直接全量）

1. 把静态通道门控改为 **input-dependent 的跨 block 注意力**（借鉴 AttnRes：
   每 block 一个可学习 query 对历史 mem 做 softmax 聚合，而不是固定通道 SE）；
2. 缩小/稀疏化记忆支路（memory_ratio 0.125、仅 stage 5、加零初始化残差），
   先把"额外容量"与"历史选择"分离；
3. 先修公平对照：加入同参数量加宽 backbone 对照，回答"收益是不是只来自参数量"；
4. 若 from-scratch 是主因，评估是否需要统一改用预训练骨干重跑全矩阵
   （成本高：23 run × ~4.2h；需等本轮结束并让用户知情；不可只给实验组开小灶）。

## 3. DCCA（DCT 频域通道注意力）失效或归因不清时的诊断

### 3.1 实现事实（`DEIM-main/engine/deim/HS_FPN.py`、`hybrid_encoder.py`）

- `hfp_laterals` 两个实例（C3/C4 横向特征，`hidden_dim=256`），
  `DctSpatialInteraction_fft_SMSA` 内部就是 `DctSpatialInteraction1`。
- 流程：逐通道 2D DCT（`torch_dct.dct_2d`，`norm='ortho'`，fp32）→ 硬掩码把左上角
  `int(H*0.2) × int(W*0.2)` 置 0（默认 `ratio=(0.20,0.20)`，C3/C4 相同）→ IDCT →
  `out_high = x * dct_high`（逐元素相乘）→ `select2`（两层 3×3 Conv + LeakyReLU）→
  `channel_attn = SCSAPlug`（avgpool 7×7 → 1×1 pre → GroupNorm(1,C) → 1×1 QKV →
  token softmax → 1×1 proj → nearest 上采样）→
  `out = x + α*out_high_conv + β*out_high_channel`，α/β 为标量参数**初值 0.5**。
- 相对 base 参数量 +3.02M（46.68M vs 43.66M）；仅 base 与 DCCA 两行在 queue 中
  有 3 seeds（seed0/1/2）与 ratio 0.1/0.3 两档额外 run。

### 3.2 为什么可能"不起作用/不稳定"（按可能性排序）

| 假设 | 机制 | 检验方式 |
|---|---|---|
| D1 硬高频掩码并非有效频率选择 | 固定丢弃左上角 20%×20%，是全图全局 DCT 的粗糙高/低通（同时保留了单轴低频分量），不是 FcaNet 的多频分量通道描述符。FcaNet (ICCV 2021) 的 49 个单分量消融里，**最高频分量反而最差**（75.72 vs ~76.3–76.7），几乎其他分量都与 GAP 差 ≤0.5%；固定硬掩码还会引入 spectral bias（UniDet-D, DDPR 报告可见/红外/不同退化下能量分布不同，硬截止失效）。 | 看已排的 `v2_dcca_r01/r03`（ratio 0.1/0.3）是否对结果敏感；训练/评估后可视化不同通道高频能量与火焰相关性；pilot 改**可学习 soft mask（sigmoid 门控）**或 block DCT/FcaNet 式多分量选择。 |
| D2 高频增强放大噪声/难负样本 | 火焰检测场景里车灯、强光、焊接电弧、反射、蒸汽/烟雾边缘都在高频；文献（MFADM/VHeat、MA-FCA、YOLO-Fire/HFFM、DDPR）指出**不加选择的高频增强会导致虚警率上升**；CTM-DETR（红外林火）还观察到火焰区域低/中频能量占主导（低频能量 68.2%→82.7%，高频 9.7%→3.0%）——若我们的火焰信号更多在低中频，只增强高频可能抓错信号。 | 查 false-positive 分析（B6）与 AP50/AP75/APs/APl 的分组结果；按目标尺寸/亮度/负样本切片测 FP；pilot 同时保留低频/可学习频带权重（HiLo/soft mask）。 |
| D3 `x * dct_high` 二次调制与非零残差初始化 | 逐元素相乘使输出尺度≈`x * 高频残差`（通常很小），又被随机初始化的 `select2` conv 处理；α/β=0.5 非零初始化把随机噪声直接加回特征；from-scratch 小数据下可能拖累收敛或引入方差。 | 记录训练早/中期 `out_high_conv`、`out_high_channel` 与主分支的范数比、α/β 学习曲线；pilot：α/β 零初始化、把 `skip * dct_` 换成 `dct_` 或加性和、加 LayerScale。 |
| D4 复合模块归因不清 | 实现包含 DCT 高频分支 + 两层 3×3 conv + **SCSAPlug（SMSA + PCSA）**；论文 R3-3 明确问 ChannelAttn 是什么、alpha/beta 如何初始化。若只看 DCCA vs base，无法分清收益来自 DCT 掩码、conv 还是 SCSAPlug；reviewer R1-6/R3-3 也会质疑公式与实际不符。 | 需要拆分 pilot（3 个 1-run 配置）：仅 DCT 分支（无 SCSAPlug）、仅 SCSAPlug（无 DCT）、仅 conv；各 ~4.2h，等主队列结束或替换低优先级 run 后再排队。 |
| D5 位置/尺度/数据限制 | 只作用于 feeding top-down FPN 的 C3/C4 横向特征（256 通道，stride 8/16），小目标、模糊火焰的细节可能在更浅层已丢失；全图 DCT 对局部火焰形态不敏感（相位/位置混叠）。 | 看 APs/APm/APl；pilot 放在更浅层（C2）或改用局部块 DCT（8×8 patch）；检查特征图尺寸（64×64/32×32）下 0.2 比例对应的截止频率。 |
| D6 噪声/参数不公平 | DCCA 多 3.02M 参数（约 7%），且旧论文 "+3.1 mAP" 可能受旧协议/checkpoint 混用污染（A1/A3 已证实旧产物混用 last.pth/test）。 | 对照参数量匹配；等 clean 协议结果；若 DCCA 仍显著高于 base 且多 seed 一致，再讨论其增量是否只是容量；否则按 H2/statistics 处理。 |

### 3.3 相关文献/源码

- FcaNet (ICCV 2021, arXiv:2012.11879)，代码 <https://github.com/cfzd/FcaNet>：
  多频谱 DCT 通道注意力；最高频分量单用最弱；COCO 检测 Faster R-CNN R50 36.4→39.0 AP。
- UniDet-D (arXiv:2506.12324)：固定 DCT 索引选择有 spectral bias，建议可学习门控。
- DDPR（可见-红外烟雾）：固定硬高通在模态间失效，改用可学习 soft high-pass mask。
- MA-FCA（MDPI Fire 9(5):182）、MFADM/VHeat（Remote Sensing 17(12):1994）、
  YOLO-Fire/HFFM（Remote Sensing 18(10):1663）：高频增强可能放大 NIR 噪声/误报，
  需要频率选择/低高通分支。
- CTM-DETR（Scientific Reports 2026, s41598-026-51195-6）：红外林火
  RT-DETR + 频域 GlobalFilter；火焰区低频能量占主导。
- PWM-Net（Discover Computing）：无人机林火频域增强（FcaNet 风格多谱门控）。

### 3.4 候选改进（若确认无效）

1. soft/learnable frequency mask（替代固定 20% 角块），或 FcaNet 式按通道组选择
   多个 DCT 分量作为通道描述符；
2. 拆开 DCT / conv / SCSAPlug 三者做 component ablation，必要时删掉冗余部分
   降低 3M 参数；
3. 双频带（low/mid + high）或 HiLo 并行分支，抑制高频噪声；
4. α/β 零初始化 + LayerScale，改善 from-scratch 稳定性。

## 4. MAL（`loss_labels_mal`）失效或"只改口径"时的诊断

### 4.1 实现事实（`DEIM-main/engine/deim/deim_criterion.py` L98–161）

- VFL：
  `target_score = q`（matched box IoU，detach）；
  `weight = alpha * p^gamma * (1 - target) + target_score`
  （正样本权重 `q`，负样本权重 `alpha * p^gamma`，配置 `alpha=0.75, gamma=2.0`）。
- MAL（`mal_alpha=None` 时）：
  `target_score = q^gamma`（L152）；
  `weight = p^gamma * (1 - target) + target`（L156），其中 `target` 是 one-hot
  类别指示（正样本=1）；
  即正样本权重 **1**（不是 `q`，也不是 `q^gamma`），负样本权重 **`p^gamma`（没有
  `alpha=0.75` 系数）**；**同一个 `gamma` 同时控制正样本目标指数和负样本 focal 权重**。
- 因此实际 MAL 相对 VFL 有 **三处差异**，不只是论文/审稿意见所说的 "`q` 换成 `q^gamma`"：
  ① 正样本软目标 `q → q^γ`；
  ② 正样本损失权重 `q → 1`；
  ③ 负样本权重 `alpha·p^γ → p^γ`（负样本相对权重 ×1/0.75）。
  配置里的 `alpha: 0.75` 对 MAL 不生效；`mal_alpha` 支持但没有设置。
- 梯度（正样本，对 logit z，忽略 bbox 项）：`∂L/∂z ∝ w·(σ(z) − q^γ)`。
  VFL：`q·(σ(z) − q)`；MAL：`1·(σ(z) − q^γ)`。
  例如 q=0.8：VFL 平衡点 p=0.8，MAL 平衡点 p=0.64（把高质量框的置信度也压低）；
  q=0.5：VFL 梯度 `0.5(p−0.5)` vs MAL `p−0.25`（低质量匹配被更强地推向低分）。
  负样本权重同时增强 33%。净效果是**置信度分布重塑**：压制低/中质量匹配、
  改变正负样本分数相对位置——容易表现为"AP75/精度风格上升、AP50/AR 下降、mAP 持平"。

### 4.2 观察到的旧表形态与假设

旧消融表（已被 A1/A3 质疑，只作方向参考）：加入 MAL 后 mAP 0.605→0.606（+0.001），
AP50 0.919→0.903（−0.016），AP75 0.660→0.680（+0.020），AR50 0.944→0.924（−0.020）。
这与上述"质量/阈值权衡偏移"完全一致，**不像独立的均匀提点**。待 clean_split_v2
新结果与 gamma sweep（0.5/1.0/1.5/2.0/2.5/3.0）确认。

| 假设 | 机制 | 检验方式 |
|---|---|---|
| M1 目标指数与加权口径混杂 | 同一 γ 同时用于 `q^γ` 与负样本 `p^γ`；提高 γ 一边压低正样本目标，一边强化难负样本挖掘，两种效应相反，导致 γ=2 不是最优点、mAP 持平。 | 用已有 gamma sweep 画 `AP / AP50 / AP75 / AR50 / P / R` 随 γ 的曲线；pilot 拆分 `gamma_target` 与 `gamma_focal`（新增两个独立参数）。 |
| M2 误改了 VFL 的权重结构 | 正样本权重 1（VFL=q）与负样本缺 α=0.75 是两个额外改动；若论文声称"只把 q 换成 q^γ"就会与实现不符（审稿人 R1-7/R3-4 可能追问，属于可复现性问题）。 | 构造"最小改动 MAL"：只改 target `q→q^γ`，保留 VFL 的 weight `alpha*p^γ*(1-target)+q`；与当前 MAL、VFL 三方对比（pilot 2–3 runs）。 |
| M3 γ=2 过强/方向反了 | q∈(0,1) 时 q^2 显著压低中等质量正样本目标；如果 AP50/AR 下降为主，说明对低质量匹配压制过头，可能应 γ<1（减弱）或只降低低质量样本的 loss 权重而不是 target。 | 看 γ sweep 的单调性；若 AP75 随 γ 升、AP50/AR 随 γ 降 → 证实 tradeoff；pilot γ=0.5/1.0 重点看 AP50/AR；也可试"target 保持 q，权重用 q^γ"的 down-weight 版本。 |
| M4 与匹配/Hungarian 质量分布有关 | 匈牙利匹配对低质量正样本数量有限或本身质量高（IoU 分布偏高），q^γ 改变很小；或 AP 计算中排序对单调变换不敏感，只有训练动态受影响。 | 训练后统计 matched pair 的 IoU 分位数（1/5/10/25/50%）；若低质量比例很低，MAL 天然无效；统计 score 分布/校准曲线。 |
| M5 小数据噪声 | 同上：MAL-only 仅 1 seed；0.1–0.5 AP 不可判定。 | 等多 seed / 追加 MAL-only seed；报告 mean±std。 |

### 4.3 相关文献/源码

- VarifocalNet / VFL（arXiv:2008.13367），代码
  <https://github.com/hyz-xmaster/VarifocalNet>：VFL 正样本无 γ 抑制、负样本 α·p^γ；
  质量目标线性影响 AP50/AP75。
- Soft Varifocal Loss（IEEE OBB 检测，2026）：VFL 比 QFL AP50 高但 AP75 −0.94；
  soft-label 权重可回收 +2.9 AP75，说明质量目标设计直接影响 AP50/AP75 权衡。
- 水下 AIVFLoss：`α(IoU)=δ+(1−δ)·IoU^β`，高 IoU 放大梯度、低质量衰减，目标 AP75。
- SlideVarifocalLoss（2025）：VFL + SlideLoss（按均值 IoU 的困难样本加权）。
- 关于 "减少平衡超参数" 的表述：VFL 本来就用 α/γ；MAL 又引入 γ 并且 code 里
  实际去掉了 α（因为 mal_alpha=None），应明确说明并做敏感性实验，不能声称无需超参。

### 4.4 候选改进（若确认无效/只 tradeoff）

1. 先做"最小改动 MAL"（保留 VFL weight 结构，仅 `q→q^γ`）与当前 MAL 对比；
   如果最小版有效，再考虑是否保留权重改动；若最小版无效，说明 target 指数无益；
2. 拆分 `γ_t`（target）与 `γ_f`（focal），恢复 `alpha`；或采用 IoU^β 加权思路：
   `w = (q)^β` 作为正样本权重、target 保持 q；
3. 用 p/R 曲线、score 分布与阈值扫描决定论文叙事：若确实只提升 AP75 而降低
   AP50/AR，应如实报告权衡（或按 reviewer 要求报 P/R/AP50/AP75），不要宣称全面提升；
4. 验证 `gamma` 敏感性后给出选择依据（审稿人 R1-7/R3-4 明确要求）。

## 5. 当前已排队实验能回答什么（不新增成本）

- `M0..M7`（core 8 组合）：回答单模块/组合在 clean 协议下的真实增益与交互；
- `C1/C2/C3`（A5）：拆分 CoordAtt vs DHF（回答 R2-9）；
- 3 seeds：base/DCCA/full 给噪声底与均值±std（但 DHF/MAL-only 仍单 seed）；
- gamma sweep（5 档额外）：回答 M1–M3 的 γ 单调性与 AP50/AP75 权衡；
- DCCA ratio 0.1/0.3：回答 D1 的频率掩码敏感性；
- 不足以回答：DCCA 组件拆分（D4）、DHF 机制变体（H1/H6）、MAL 最小改动（M2）、
  参数量公平对照（H3）——**等主队列结束或用户确认后再排 pilot**。

## 6. 结论写入论文/回复信的口径规则

- 若某模块在多 seed 下 ΔAP 不显著或为负：如实报告其贡献有限，优先修改论文主张
  与回复信（"ablation suggests ... only marginal / not significant; we report
  it honestly / revise claim"），不要强行包装；评审更看重可复现与诚实。
- 若某模块只在高 IoU/AP75 或特定尺寸上有稳定收益而 AP50 下降：写成"质量-召回/
  阈值权衡"并给出 P/R 与 AP50/AP75，而不是"全面优于基线"。
- 若所有改进都无效：说明问题在协议/数据/预训练/容量而非单个模块，评估是否
  需要统一改用预训练骨干或调整论文定位（应用/工程型贡献 + 诚实消融）；所有
  数字以 `experiments/runs/` 与 `eval_unified.py` 输出为唯一证据。

## 7. 参考链接（调研来源，写入论文前需逐条核对原文）

- DenseFormer: https://arxiv.org/abs/2402.02622 ; https://github.com/epfml/DenseFormer
- Attention Residuals: https://huggingface.co/papers/2603.15031 ; https://github.com/MoonshotAI/Attention-Residuals
- FcaNet: https://arxiv.org/abs/2012.11879 ; https://github.com/cfzd/FcaNet
- VarifocalNet: https://github.com/hyz-xmaster/VarifocalNet
- NEU-DET plug-and-play 统计审计: https://zenodo.org/records/24012969
- UniDet-D: https://arxiv.org/html/2506.12324v1
- CTM-DETR: https://www.nature.com/articles/s41598-026-51195-6
- MFADM/VHeat (Remote Sensing): https://www.mdpi.com/2072-4292/17/12/1994
- YOLO-Fire/HFFM (Remote Sensing): https://www.mdpi.com/2072-4292/18/10/1663
- MA-FCA (Fire): https://www.mdpi.com/2571-6255/9/5/182
- PWM-Net (Discover Computing): https://link.springer.com/article/10.1007/s10791-026-10508-z
