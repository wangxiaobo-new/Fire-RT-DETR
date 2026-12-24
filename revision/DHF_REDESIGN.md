# DHF 快速改进方案：AttnRes 风格深度注意力 + replace memory 模式

> 日期：2026-12-19
> 依据：seed0 早期消融结果 + 2024–2026 跨层/深度特征聚合文献与源码调研。
> 目标：先做一个改动小、可解释、成本低（1 run ≈ 3.5h）的 pilot，验证 DHF 本身能否有效，
> 同时消除"额外通道容量"和"静态门控"两个混杂因素。

> **版本核对补充（2026-12-19）**：`Conv_Channel_HistoryFusion2` 是旧最优完整模型
> `Channel_memory_fuse3_MAL`（val AP 0.5755）实际使用的融合实现，当前 paper_v2 `full` 配置
> 与其 state_dict key/shape 完全一致；其余多个 HistoryFusion 类为死代码/历史版本。
> 另：DenseFormer/AttnRes/MUDDFormer 方向此前已有旧尝试（`FixedQueryHistoryFusion`、
> `BlockAttnRes.py`/`PResNet_attnres`），旧 AttnRes 长程未超基线；视频流 memory-bank/
> ConvGRU/写入门控调研见 `revision/DHF_VERSION_AUDIT.md`，本文 AttnResHistoryFusion 属于
> STM/STCN 式逐像素历史读取的 CNN 适配。

## 1. 现有 DHF 的证据（seed0，val，单 seed）

- `v2_dhf_seed0` (DHF+内嵌 CoordAtt) 相对 base：AP +0.0201；但
  `v2_dhf_nocoordatt_seed0` 相对 base 仅 **+0.0008 AP**；`v2_coordatt_only_seed0`
  (仅 CoordAtt) 相对 base +0.0314 AP。
- A5 控制组（C0=`v2_dcca_mal_seed0` AP 0.2903）：
  C1=CoordAtt only 0.2986 (+0.0084)，C2=DHF 无 CoordAtt 0.2680 (−0.0222)，
  C3=full 0.2810 (−0.0093)。
- 结论（待多 seed 确认）：DHF-only 的增益主要来自内嵌 CoordAtt；**当前 DHF 机制本身
  在无 CoordAtt 时几乎无效甚至负收益**。同时旧实现有两个混杂：
  1. 融合是**静态通道 SE 门控**：`GAP(concat tokens)→LN→MLP→sigmoid→gate*feats+feats`，
     gate 非零初始化（sigmoid≈0.5），并非 input-dependent 的跨深度选择；
  2. `torch.cat([out, fused_mem])` 额外增加 C_m 通道（width→width+C_m，
     branch2c 参数 +约 0.85M，fusion +约 0.32M），收益/损失可能来自容量而非历史融合。

## 2. 调研：2024–2026 最新相邻机制如何做跨层/深度聚合

| 机制（年份） | 深度权重怎么来 | 初始化 | 规模/代价 | 验证场景与结论 |
|---|---|---|---|---|
| DenseFormer (2024, arXiv:2402.02622) | 每层对之前所有层输出的加权平均（DWA），权重为学习到的静态标量/向量 | 接近残差 | 参数 O(L²)，缓存 O(L) | 16 层消融中静态权重几乎零增益（1.767 vs baseline 1.766）；需要 input-dependent 权重 |
| Attention Residuals / Block AttnRes（MoonshotAI, 2026, arXiv:2603.15031） | 每层一个可学习 pseudo-query `w_l`，key = 无参数 RMSNorm(历史表示)，softmax over depth，value=原始表示；Block AttnRes 按 block 摘要聚合（约 8 blocks） | query 零初始化→初始均匀平均 | 仅为 query 向量；Block 版 O(N·d) | 深层 LLM 预训练 1.4T tokens 有稳定增益；与 DenseFormer 静态权重对比明显 |
| Hyper-Connections（字节，ICLR 2025, arXiv:2409.19606） | 多条 residual streams；用 RMSNorm(H) 经 tanh 生成动态 width/depth 混合矩阵 `A_m, A_r, B` | 静态部分=ResNet/Identity，动态部分 **零初始化**（scale 0.01），初始等价残差 | 少量线性层 | LLM/视觉主干；靠"静态恒等 + 动态小残差"稳定训练；mHC 进一步用 Sinkhorn 约束混合矩阵 |
| MUDDFormer（ICML 2025, arXiv:2502.12170） | 多路动态 dense connections：Q/K/V/R 各自按当前位置动态生成连接权重，解耦维度流 | 残差兼容初始化 | +0.23% 参数 / +0.4% 计算 | 声称 1.8–2.4× 计算效率（LLM 预训练） |
| 现有 DHF 实现（本项目 `Conv_Channel_HistoryFusion2`） | GAP→通道 MLP→sigmoid 的**通道级 SE 门控**；`gate*feats+feats`；concat 后 1×1 降维 | 非零（≈0.5），随机 1×1 | 额外 concat 通道（+~1.17M，无 CoordAtt 时） | seed0 无 CoordAtt 时 ≈ base（+0.0008 AP） |

共同结论：
1. **有效的深度聚合几乎都需要 input-dependent 权重**（per-layer query / per-position 动态），
   静态或仅通道 pooling 的权重容易退化为容量或恒等；
2. **零初始化恒等/小残差**是稳定训练的关键（HC、AttnRes 等），尤其 from-scratch 小数据；
3. 这些机制本身很小（query 向量 / 1×1 线性），不需要 Transformer；CNN 特征图可把
   `(B,C,H,W)` 当作带空间位置的 token 做深度 softmax 注意力；
4. 本项目 from-scratch（pretrained=False）、1611 张训练图，**参数越少、初始越接近
   基线**越不容易过拟合/干扰优化。

## 3. 快速改进方案（已实现代码与配置）

### 3.1 新融合模块 `AttnResHistoryFusion`（`DEIM-main/engine/backbone/PResNet_dense.py`）

对每个 block 的候选集合 `[current_mem, mem_0, ..., mem_{i-1}]`（shape `(B,C_m,H,W)`）：

```
v_t        = 候选 memory 切片 t                        # (B, C_m, H, W)
k_t        = RMSNorm_C(v_t)                            # 无参数、逐像素通道归一化
logit_t(p) = <q_block, k_t(p)> / sqrt(C_m)             # 每 block 一个可学习 query 向量
alpha(p)   = softmax_t(logit_t(p))                     # 逐像素、input-dependent 的深度注意力
mix(p)     = sum_t alpha_t(p) * v_t(p)
out        = current_mem + proj_1x1(mix)               # proj 权重量级零初始化
```

- 初始化时 `proj=0` ⇒ `out == current_mem`，**精确恒等**，不扰动基线；
- 参数：每 block `C_m + C_m²`（1×1 conv），全 backbone 共约 5.4 万参数
  （旧 conv fusion 约 31.6 万；不需要额外 concat 通道后合计少 1.11M）；
- AMP 下 logits/softmax 用 fp32 计算，value 保持原 dtype；
- 默认 `dense_fusion_mode='conv'`/`dense_memory_mode='concat'` 行为**完全不变**（向后兼容）。

### 3.2 `replace` memory 模式（`dense_memory_mode: replace`）

新增配置开关，`DenseMemoryBottleNeck` 在 `replace` 模式下：

```
keep = out[:, :keep_channels]
out  = cat([keep, fused_mem], dim=1)   # 仍是 width 通道；不再额外 concat C_m 通道
```

- 分支2c 输入通道恢复 `width`（与标准 bottleneck 一致），CoordAtt 也在 `width` 上；
- 去掉"额外通道容量"混杂，参数量与基线几乎一致；
- 在 `conv` 旧模式下保持 `concat`，不改变已跑结果。

### 3.3 新 pilot 配置与队列（只增不改）

- `DEIM-main/configs/paper_v2/v2_dhf_attnres_nocoordatt_seed0.yml`
  （复制自 C2 `v2_dhf_nocoordatt_seed0`，仅新增 `dense_fusion_mode: attnres`、
  `dense_memory_mode: replace`；DCCA+MAL 固定、无 CoordAtt）
- `DEIM-main/configs/paper_v2/v2_full_attnres_seed0.yml`
  （复制自 full，DHF 换新融合 + replace，其余不变）
- 新队列：`experiments/queue_pilot_attnres.yaml`（2 个 run；单卡串行，**不要在当前
  `paper_v2_queue` 运行期间启动**）。主队列结束后执行：
  ```bash
  python3 pipeline/run_queue.py --queue experiments/queue_pilot_attnres.yaml --dry-run
  python3 pipeline/run_queue.py --queue experiments/queue_pilot_attnres.yaml
  ```
  或只跑 clean pilot：
  `python3 pipeline/run_queue.py --queue experiments/queue_pilot_attnres.yaml --only v2_dhf_attnres_nocoordatt_seed0`

### 3.4 已做的本地验证（未占 GPU，不影响正在跑的队列）

- `py_compile` 通过；模块级 CPU 前向/反向通过；
  `identity_at_init=True`；out_proj 梯度非零，query 在 out_proj 更新后梯度非零；
- 完整模型 CPU 构建：
  - `v2_dhf_attnres_nocoordatt_seed0`: 46,737,555 params
    （C0 `v2_dcca_mal` 46,683,730；旧 C2 `v2_dhf_nocoordatt` 47,850,946）
  - `v2_full_attnres_seed0`: 46,854,579 params（旧 full 48,014,104）
- `run_queue.py --dry-run` 对 pilot 队列解析成功。

## 4. 判读标准（pilot 结果怎么用）

- 主对比：`v2_dhf_attnres_nocoordatt_seed0` vs `v2_dcca_mal_seed0` (C0)
  与 vs `v2_dhf_nocoordatt_seed0` (C2)。若 AP/AP50/AP75 提升且 > seed 噪声
  （等 3 seed 后看 mean±std），说明动态深度注意力有效，可扩到 3 seeds 并写进论文；
  否则按 `revision/FAILURE_DIAGNOSIS.md` 进入下一轮诊断（检查 attention 熵/权重、
  收敛、数据规模；考虑预训练骨干或改用更简单的历史残差/学习率策略）。
- 辅助对比：`v2_full_attnres_seed0` vs `v2_full_seed0`；注意 full 变化同时包含
  replace（通道减少）与 CoordAtt 输入宽度变化，解释时需区分。
- 同时报告参数量/FLOPs/显存/FPS（B4 协议），并记录是否仍只有单 seed。

## 5. 参考来源（调研线索；正式引用前核对原文）

- DenseFormer: arXiv:2402.02622, <https://github.com/epfml/DenseFormer>
- Attention Residuals / Block AttnRes: arXiv:2603.15031,
  <https://github.com/MoonshotAI/Attention-Residuals>
- Hyper-Connections (ICLR 2025): arXiv:2409.19606,
  <https://github.com/lucidrains/hyper-connections>；mHC arXiv:2512.24880
- MUDDFormer (ICML 2025): arXiv:2502.12170, <https://github.com/Caiyun-AI/MUDDFormer>
- 相关综述/对比：llm-infra-atlas residuals notes（DenseFormer vs AttnRes vs mHC）
