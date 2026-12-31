# AttnRes 版 DHF 的结构与设计缺陷审计

> 日期：2026-12-23
> 对象：`DEIM-main/engine/backbone/PResNet_dense.py` 中新增的 `AttnResHistoryFusion`（L794 起）及
> `dense_memory_mode='replace'` 接入；配置 `v2_dhf_attnres_nocoordatt_seed0.yml`、`v2_full_attnres_seed0.yml`。
> 对照工作：Attention Residuals / Block AttnRes（MoonshotAI，2026，arXiv:2603.15031，官方 README 伪代码）、
> XAttnRes（arXiv:2604.03297）、Delta Attention Residuals（arXiv:2605.18855）、Hyper-Connections（ICLR 2025，
> arXiv:2409.19606）、Stream Collapse（CIKM 2026，arXiv:2606.03483）、DenseFormer（NeurIPS 2024，arXiv:2402.02622）、
> MUDDFormer（ICML 2025，arXiv:2502.12170）。

## 1. 当前实现的实际结构（代码事实）

### 1.1 `AttnResHistoryFusion`（`PResNet_dense.py` L794-840）

```python
class AttnResHistoryFusion(nn.Module):
    def __init__(self, mem_channels, num_blocks):
        self.query = nn.Parameter(torch.zeros(mem_channels))       # 全零 query
        self.out_proj = nn.Conv2d(mem_channels, mem_channels, 1, bias=False)
        nn.init.zeros_(self.out_proj.weight)                      # 全零投影
        self.scale = mem_channels ** -0.5
    def forward(self, query_idx, current_mem, history_mem_list):
        tokens = [current_mem] + history_mem_list                  # 候选 = 当前 + 所有历史
        v = stack(tokens, dim=1)                                   # (B,T,C_m,H,W)
        v_norm = RMSNorm_C(v.float())                              # 无参数、逐像素通道 RMSNorm
        logits = (v_norm * query).sum(dim=2) * scale               # 每 block 一个共享空间 query
        alpha = softmax(logits, dim=1)                            # 逐像素 depth softmax
        mix = sum_t alpha_t * v_t
        return current_mem + out_proj(mix)                         # 当前 memory + 零初始化 1x1(mix)
```

### 1.2 接入方式

- `DenseBlocks.__init__`：`fusion_mode='attnres'` 时为每个 block i 单独创建
  `AttnResHistoryFusion(mem_channels=C_m, num_blocks=i+1)`（stage4 C_m=64，stage5 C_m=128）。
- `DenseMemoryBottleNeck.forward`：
  - `branch2a(x) → branch2b(out)`，从 branch2b 输出 `out` 的最后 25% 通道切出 `mem_i`
    （`DenseMemoryAllocator.select_memory`，`dense_memory_ratio=0.25`）；
  - `fused_mem = fusion(block_idx, mem_i, history_mems)`（候选 `[mem_i, mem_0..mem_{i-1}]`）；
  - `memory_mode='replace'`：`keep = out[:, :keep_channels]; out = cat([keep, fused_mem])`，
    用 `fused_mem` 替换 branch2b 输出的最后 C_m 通道，不再 concat 额外通道；
  - 再经 `coord_att`（无 CoordAtt 配置为 Identity）和 `branch2c`，最后加残差。
- `DenseBlocks.forward`：每 block 前向完成后把**原始** `cached_branch2b_mem` 写入 `history_full` 的槽位
  `i`（预分配 `(n_blocks,B,C_m,H,W)`），下一个 block 读取前缀 `history_prefix`；
  `history_detach=False`（梯度贯穿 stage 内所有 block）。
- 配置：`dense_stages=[4,5]`（res_layers.2/3，stride 16/32；6+3 blocks → 5+2=7 个融合模块）；
  `pretrained=False`，150 epoch，全参数训练 + 显式 `freeze:`（`freeze_bn_stats=true`）。

## 2. 与相关论文的结构对照

| 机制 | 论文做法 | 当前实现 | 差异 / 潜在问题 |
|---|---|---|---|
| **Attention Residuals**（LLM MLP/Attn blocks） | 每层 `h_l = Σ_{i<l} α_{i→l} v_i`，`K=RMSNorm(V)`，`logits = q_l·K`，`α=softmax(logits)`；**输出是候选的凸组合**；每层一个 learned pseudo-query；Block 版把层分组为 ~8 个 block 摘要 | `out = current_mem + out_proj(mix)`，**不是凸组合**；额外 1×1 投影（全零初始化）把 mix 投回通道再加回 current；query 与 out_proj 都全零初始化 | ① 偏离 AttnRes 的"纯 attention 聚合"语义，当前输出主干是 current + 小幅投影，attention 作用被压缩到 25% 通道的一个残差支路；② `out_proj=0` 使第一步对 query 的梯度为 0，注意力学习被延迟，且 backbone 组 weight_decay=1e-4 持续把 query/out_proj 拉向 0 |
| **Block AttnRes** | 只对 block 级摘要做 attention（O(Nd)），保留 block 内标准残差；约 8 blocks 近似 Full AttnRes | 每个 stage 内 3–6 个 block，候选是 **25% 通道 slice** 的累积 bottleneck 状态 | 候选不是完整 block 输出，而是同一 residual stream 的切片；stage5 只有 2 个融合模块，信息量很少 |
| **Delta Attention Residuals**（2605.18855） | 指出 AttnRes 对**累积 hidden states**做 attention 冗余高，深层出现 **routing collapse**（权重低对比度、max≈0.2）；改为对 sublayer 的 **delta `h_{i+1}−h_i`** 做 attention，max≈0.6，220M–7.6B 稳定提升 | 候选 `mem_i` 是残差累计后的 branch2b 输出切片，相邻 block 高度相关；**没有使用 delta 候选** | 结构性冗余与 Delta AttnRes 描述的失败模式一致；可能 α 近似均匀、退化为平均历史；当前没有任何 α 熵/max 权重诊断 |
| **XAttnRes**（2604.03297） | 跨 stage 全局 feature history pool（encoder+decoder stage 输出），每 stage pseudo-query attention 聚合所有先前 stage；用 spatial pooling + 1×1 channel projection 处理跨分辨率；可替代 skip connection | 只在**同一 stage 内**跨 block 聚合，无跨 stage、无跨分辨率对齐 | 我们的定位避开 FPN 职责（stage 内），但也意味着信息来源仅是 C3/C4 内 25% 通道的 block 历史；与 XAttnRes 的差异必须在论文中说明（且不能宣称 novel 于"CNN AttnRes"整体） |
| **Hyper-Connections / Stream Collapse**（2409.19606 / 2606.03483） | HC 用多 residual stream + 动态混合，动态部分零初始化 + 静态近恒等；Stream Collapse 指出多流初始对称会塌缩到单一 dominant stream，提出 **LSS（learnable stream scaling）** 打破对称 | query 全零 → 初始所有 logits=0（完全对称/均匀）；无 stream scale、无多样性或熵正则、无 LSS | 初始对称 + 可能持续均匀；没有诊断或防塌缩机制；若注意力未真正分化，"动态历史选择"只是平均池化 |
| **DenseFormer**（2402.02622） | 静态标量 WDA 权重；AttnRes 消融显示静态权重几乎无增益 | 我们改成了 input-dependent query，但额外投影和候选冗余可能使其退化到近似静态平均 | 需检查 α 的方差/熵，确认是否真的 input-dependent（否则与静态 DenseFormer 无异） |
| **MUDDFormer**（2502.12170） | 多路（Q/K/V/residual）动态 dense connection，per-position/stream 权重；收益来自精细动态性，但显存/速度开销明显 | 单 query 单 head、仅 25% 通道、仅 1×1 零初始化投影；无多路解耦 | 表达力可能不足；增加多路/head 在 CNN 小数据上也会过拟合，需权衡 |
| **小数据门控融合**（FiLM/gated residual，2025–2026 检测/多模态工作） | 保护主路径 + 零初始化残差门控是小数据安全默认；但门控初始化若过保守（全 0）容易学不动 | 我们的结构是"极保守恒等初始化"：训练初期近似无 DHF；加 150 epoch 从零训练、593 组小数据、AdamW wd | 初始安全但可能永久欠拟合；需要合适的小 scale 初始化或两阶段解冻/更大学习率/消融验证 |

## 3. 具体设计缺陷清单（按影响排序）

### D1. 输出形式偏离 AttnRes：`current_mem + Conv1x1(mix)` 而非凸组合，且 1×1 全零初始化
- 位置：`AttnResHistoryFusion.forward` L826-840（return 行）；`__init__` L815-818。
- 问题：
  1. `mix = Σ α_t v_t` 应是深度注意力输出，但这里又通过一个可学习 1×1 投影加回 `current_mem`；
     attention 学到的"选哪层"信号必须通过 1×1 混合通道才能影响特征，1×1 可能学成与 α 无关的固定混合；
  2. `out_proj=0`：初值精确恒等（好），但第一步 `dL/dquery = 0`（因为梯度经过 out_proj=0），
     query 要等 out_proj 先更新后才开始学深度权重；backbone 参数组 `weight_decay=1e-4` 又同时衰减 query 和 out_proj，
     容易让注意力长期停留在近均匀/小幅度状态；
  3. 加性 `current_mem` 与候选里的 `current_mem` 重复出现（残差 + attn 两个通路同时计入当前 slice），
     有效权重不是 softmax 归一化的 1；与 AttnRes 的 `h_l = Σ α_i v_i` 语义不一致。
- 对照 AttnRes 官方伪代码：`h = einsum('nbt, nbtd -> btd', logits.softmax(0), V)`，没有额外 out_proj/加性 current。
- 可能后果：DHF 实际退化为"当前 slice + 小幅平均历史投影"，解释为什么 val/test 上相对 C0 只有 AP50 微涨、AP75 不升。

### D2. 候选是累积残差状态，冗余高，缺少 Delta 变换（Delta AttnRes 的已知失败模式）
- 位置：`DenseBlocks.forward` 写入 `mem_i=block.cached_branch2b_mem`（原始 branch2b 切片，残差累计后的中间状态），
  `AttnResHistoryFusion.forward` 直接对 `[current_mem, history_mem]` 做 softmax。
- 问题：相邻 block 的 `mem_i` 高度相关/量级接近；用单个 query 对相似 key 做 softmax，logits 对比度低，
  容易得到接近均匀的 α（Delta AttnRes 报告的 routing collapse：max weight≈0.2；HC Stream Collapse 类似）。
- 对照：Delta AttnRes 用 `v_i = h_{i+1} − h_i`（sublayer 增量）后 max weight≈0.6 且稳定提升；我们 idea 报告 I1 已提出 Delta-AttnRes，但尚未实现。
- 可能后果：depth attention 退化为平均历史；AP50 提升可能来自平均/平滑效应，而不是"选择性检索历史"。

### D3. `replace` 模式与 CoordAtt/full 配置同时改了多个变量，归因混杂
- 位置：`DenseMemoryBottleNeck.__init__/forward` L1100-1190；`PResNet_dense` 中 `dense_memory_mode` 与 `use_coordatt`。
- 问题：
  - 旧 DHF 无 CoordAtt（C2）使用 `conv` + `concat`（branch2c 输入 width+C_m=320/640，额外 ~1.11M 通道容量）；
  - 新 AttnRes 无 CoordAtt 使用 `replace`（branch2c 输入 width=256/512，无额外容量）；
  - 新 full_attnres 以 `replace` 让 CoordAtt 输入从旧 full 的 width+C_m 变为 width；
  - 因此 `AttnRes nocoordatt` vs `C2` 同时改变了融合器和通道容量；`full_attnres` vs `old full` 同时改变了融合器、通道容量、CoordAtt 输入宽度三个因素。
- 缺少的控制实验：`conv DHF + replace`（旧融合器去容量）、`AttnRes + concat`（新融合器保留容量）、`AttnRes + CoordAtt(width+C_m)` 等。
- 已有数据能公平隔离的是 `AttnRes 无 CoordAtt` vs `C0`（两者都是标准 ResNet width + DCCA+MAL，只差 AttnRes 模块本身）：
  val AP 0.2908 vs 0.2903（持平）、AP50 +0.050、AP75 −0.030、AR100 −0.055；3-seed AttnRes mean 0.2869±0.0093 vs C0 single 0.2903 —— **AttnRes 本身未显示净收益**。
- 因此目前不能把 `full_attnres` 0.2742 简单归因于"AttnRes 与 CoordAtt 不兼容"，也不能把旧 C2 0.2680→新 0.2908 的差异全归于"动态注意力"。

### D4. 只在 25% 固定连续通道切片上做历史融合，覆盖太窄
- 位置：`DenseMemoryAllocator` 的 `select_memory` 取 `x[:, keep_channels:]`（最后 25% 通道），
  `memory_ratio=0.25`，stage4 C_m=64、stage5 C_m=128；所有 block 用同一通道位置。
- 问题：剩余 75% 通道完全不做深度历史选择；固定切片不是可学习的通道选择；对火焰这种需要通道多样性/高频特征的任务，25% 通道选择的注意力信号可能被其余通道淹没；AttnRes 无 memory_ratio 消融（0.125/0.5/full）。
- 可能后果：模块影响幅度小，val/test 差异接近 seed 噪声；AP50/APs 有小幅收益但 AP75 不升（定位通道可能未覆盖）。

### D5. 只作用于深层 stage（stage4/5, stride 16/32），且候选为同 stage 同分辨率的小切片
- 位置：`dense_stages=[4,5]`；stage4 有 5 个 fusion、stage5 有 2 个；候选数最多 6。
- 问题：512 输入下 stride16/32 特征分别为 32×32/16×16，小目标火焰只有 1–3 像素；高分辨率细节（stride4/8）不参与历史融合；与 `FAILURE_DIAGNOSIS.md` H4 一致，且无 stage4/stage5 单独消融。
- 可能后果：小目标 APs 提升有限、AP75 定位下降；和 DCCA 只在 C3/C4 的频域增强叠加也限制互补性。

### D6. 无注意力诊断/正则，缺少防 routing collapse 机制
- 当前无 α 的最大值、熵、方差、各候选平均权重记录；也没有熵惩罚、多样性正则、温度、LSS per-stream scale。
- 对照：Delta/AttnRes/HC 都明确关注权重分布（max weight、熵、方差）；Stream Collapse 提出 LSS。
- 结果：即使训练完成也无法判断 α 是否真的 input-dependent/选择性；如果 α≈均匀（1/T），则 DHF 等价于对历史 slice 取平均，与静态融合无异。

### D7. 单 query + 无局部空间建模，注意力 logits 纹理噪声大
- `logits_t(p) = <q, RMSNorm(v_t(p))>/sqrt(C_m)`：query 是空间共享的单个 C_m 向量，只在通道维点积；
  每个像素独立 softmax，没有邻域平滑/局部上下文/位置偏置；对火焰边缘这种高噪声区域，逐像素 α 可能抖动。
- 对照：XAttnRes 有跨尺度空间对齐；MUDDFormer 用 per-stream decoupled weights；CNN 任务可加 depthwise 3×3 平滑 logits 或 channel-group query。
- 可能后果：AP75/边界定位下降（混合不同感受野特征破坏边缘），AP50/小目标略升（平均平滑带来召回）。

### D8. 零初始化 + weight decay + EMA 的优化动态问题
- 配置 `optimizer` 对 `backbone` 非 norm 组统一 `weight_decay=1e-4`；`query` 与 `out_proj` 均零初始化；EMA decay 0.9999。
- 问题：zero-init query/out_proj 是"安全恒等"但从优化角度是鞍点（第一步 query 梯度为 0，之后梯度小）；weight decay 把注意力参数往 0 拉；小数据从零训练 + AMP + 150 epoch（实际 warmup 8000 iter≈40 epoch）可能使 attention 欠学习；`best_epoch` 常落在 130–148（最后阶段），支持"后期才学到一点"的解释。
- 对照：HC 动态分支用 zero-init 但 **小 scale 0.01** 且静态部分近恒等；AttnRes 在大规模预训练 1.4T tokens 下学习；我们的条件不同，可能需要 query 小随机初始化或对 query/out_proj 关 weight decay、单独更大 lr。

### D9. 候选包含 current_mem + history，但 value/scale 未归一化，跨 block 幅值不同
- keys 用 RMSNorm 归一，但 values 是原始特征（不同 block 的 branch2b 输出分布/尺度可能不同）；mix 直接加权原始 value；
- 在残差网络中深 block 的幅值可能更大，softmax 选择被 key 方向决定，value 原始尺度可能放大/压缩特征；建议对 value 做 per-candidate RMSNorm 或可学习 scale，加 residual gate。

### D10. 论文定位/比较缺口（结构研究层面）
- AttnRes 是 LLM 深度残差替代；XAttnRes 已做 CNN 分割跨 stage attention；我们当前是"stage 内 block 切片 attention + 额外 out_proj"——若要做主贡献，需要明确与二者差异，并解释为什么不直接用 `h=Σαv` 或跨 stage；
- 目前缺 `AttnRes + concat`、`conv + replace`、`AttnRes delta` 等最小对照，无法分离各设计选择贡献。

## 4. 针对缺陷的最小验证/修正建议（按成本排序）

| 优先级 | 修正/实验 | 目的 | 成本估算 |
|---:|---|---|---:|
| P0 | 在保存的 AttnRes checkpoint 上 hook `AttnResHistoryFusion`，在 clean val 子集统计 α 的 mean/max/entropy/per-candidate 均值、各 stage/block 差异 | 判断是否 routing collapse / α 均匀、是否 input-dependent | CPU/GPU 几分钟，不训练 |
| P1 | 最小结构修正：`out = mix`（纯凸组合）或 `out = current_mem + s·(mix−current_mem)`（s 可学习标量初值小/0），并给 query 用小的非零初始化（如 std=1e-3~1e-2）或给 query/out_proj 去掉 weight decay | 解决 D1/D8，检查能否让 depth attention 真正生效 | 2 配置×3.5h ≈ 7h（先 1 seed） |
| P1 | 加入 Delta 候选（`Δ_t = mem_t − mem_{t−1}` 或 block 输出差）做 AttnRes（I1） | 解决 D2 累积冗余/routing collapse | 2 配置 ≈ 7h |
| P1 | 补归因控制：`conv + replace`（旧融合器去掉 concat 容量）与 `AttnRes + concat`；与 C0/C2/C3 对齐 | 解决 D3 混杂归因（回应 R2-9） | 1–2 配置 ≈ 4–7h |
| P2 | `memory_ratio` 消融（0.125/0.25/0.5 或 full-width）、stage4 vs stage5 单独启用 | 解决 D4/D5 | 2–4 配置 ≈ 7–14h |
| P2 | logit 平滑（depthwise 3×3 depth logits）或 channel-group query；value RMSNorm；熵/多样性正则 | 解决 D6/D7/D9；按 pilot 信号决定 | 2 配置 ≈ 7h |
| P3 | 若以上仍无净收益：按 `idea-stage/IDEA_REPORT.md` I3 ConvGRU / FiLM / 频域感知路由；并复核 `pretrained=False` 小数据条件（诊断见 `FAILURE_DIAGNOSIS.md`） | 结构/训练条件根因 | 各异 |

## 5. 一句话结论

当前 AttnRes 版 DHF 的**方向是对的**（input-dependent、逐像素 depth softmax、零初始化恒等、replace 去掉容量混杂），但实现上存在多个可能抵消效果的设计问题：**输出不是 AttnRes 的凸组合而是 current+零初始化 1×1 投影、候选是冗余的累积残差切片而非 delta、只对 25% 固定通道和深层 stage 做、无注意力熵/塌缩诊断、且 replace 与 CoordAtt/容量同时变化导致归因混淆**。现有 val/test 证据（3-seed AttnRes 0.2869≈C0 0.2903，AP50↑/AP75↓）与这些缺陷的预期一致；下一步应先做 P0 权重统计诊断，再做 P1 的最小结构修正/Delta 候选/归因控制实验。

---

## 2026-12-26 更新：P0(v1) + AttnRes v2 结果

- **v1 P0 诊断**（`revision/attnres_alpha_diagnostics.md/json`，`v2_dhf_attnres_nocoordatt_seed0/best_stg2.pth`）：
  7 个融合模块 normalized entropy ≈ 1.0000，mean max α ≈ 1/T（完全均匀），query 范数 0.05–0.33。
- **v2 最小修正实现**：`attnres_v2`（凸组合 + scalar gate，无 1×1 out_proj/logit 缩放，query/gate wd=0）。
- **v2 结果**（`v2_dhf_attnresv2_nocoordatt_seed0`，150 epoch，best_ep=134）：
  val AP 0.2637 / AP50 0.5763 / AP75 0.2118 / APs 0.0420（val-only；未访问 test）；
  v2 P0 诊断（`revision/attnres_v2_alpha_diagnostics.md/json`）：stage4 模块 normalized entropy 0.9998–0.9999、
  max α≈1/T；stage5 0.9314–0.9529（略偏离均匀但仍接近）→ 单靠去掉 out_proj/缩放/gate 未解决；
  根因更可能是 D2：候选 `mem_i` 是残差累计后的高度相关切片（Delta AttnRes 已指出累积状态冗余导致 routing collapse），
  需改用 delta/中心化候选（I1）或 ConvGRU（I3），而不是继续调 attention 形式。
- 结论：按 AI2_RECALL“不启动新训练、不访问 test”停止 AttnRes 方向追加训练，仅作为负结果记录已做审计；
  当前所有论文数字仍以 val-selected + 已存档 clean test 为准，新的确认性主张需另建未见场景测试。

---

## 2026-12-30 更新：v2 失败根因诊断 + v3 中心化候选（center / center_mean）

- **v2 失败根因**：检查 `v2_dhf_attnresv2_nocoordatt_seed0/best_stg2.pth`：
  7 个融合模块 `gate_logit` 仅从初值 -2.944 变为 -2.865~-2.894（σ≈0.053），
  query 范数仅 0.07–0.31（几乎未学习）；结合 P0 α 仍均匀 → 由于候选 `mem_i` 高度相关，
  `mix−current≈0`，导致 gate/query 梯度退化，与 D2（累积候选冗余）一致。
- **v3 设计**：中心化候选 `d_t = v_t − current_mem`（current token 恒为 0，softmax 自动包含
  “不更新”选项），仅对差值做 depth softmax / 均匀混合，输出
  `current_mem + σ(gate_logit) * Σ_t α_t d_t`；`center` 使用小随机初始化 query（std=0.02）
  打破对称；`center_mean` 为同结构均匀权重对照（仅学 scalar gate）。
- **配置/队列**：`v2_dhf_attnres_center_seed0.yml`、`v2_dhf_attnres_centermean_seed0.yml`
  （均 noCoordAtt、DCCA r=0.2、MAL γ=2.0、replace memory、显式 freeze；参数量
  46.6843M / 46.6837M；forward/backward smoke 通过），
  queue `experiments/queue_attnres_center.yaml`（2 runs，约 7h）；按 AI2_RECALL 只在 val 评估，
  不访问 test。判读门槛沿用 ATTNRES_DESIGN_AUDIT/AI2：center 相对 C0（0.2903）与原 AttnRes
  v1/v2 至少 +0.5 个百分点、且优于 center_mean 才继续扩展。

### 2026-12-30 结果：DHF v3 center / center_mean 首轮

- `v2_dhf_attnres_center_seed0`（val-only，best_ep=60）：**AP 0.3085 / AP50 0.6390 / AP75 0.2807 / APs 0.2077 / APm 0.2062 / APl 0.4207 / AR100 0.5786**。
- `v2_dhf_attnres_centermean_seed0`（val-only，best_ep=141）：AP 0.2818 / AP50 0.6197 / AP75 0.2147 / APs 0.1018 / APm 0.1718 / APl 0.3970 / AR100 0.5337。
- P0 诊断（`revision/attnres_center_alpha_diagnostics.md/json`）：center 的 α 归一化熵仍≈0.9998（stage4；stage5 0.94–0.98），gate σ≈0.05 几乎未变，query 模型也未明显分化；因此首轮 +0.0267 AP 相对 center_mean 不能归因于学到的深度选择，可能来自中心化残差本身、随机初始化差异（center 的小随机 query 消耗 RNG 改变后续初始化）或单 seed 波动。
- 需 seed1/2 复核 center 与 center_mean（4 runs ≈14h，val-only），确认是否稳定；若 center 稳定优于 center_mean/C0 再考虑扩展到 full+CoordAtt 或对 query 做不扰动 RNG 的确定性初始化。

### 2026-12-30 续：Delta-AttnRes v4 与 full center 配置（排队）

- 新增 `attnres_delta`：按时间顺序对 `[mem_0,...,mem_{i-1},current]` 取相邻差分
  `d_0=seq_0, d_k=seq_k-seq_{k-1}`，对差分做逐像素 depth softmax，输出
  `current + σ(gate)·Σ α_t d_t`（针对 D2 累积候选冗余；无 CoordAtt、replace memory）。
  配置 `v2_dhf_attnres_delta_seed0.yml`（46.684M，forward/backward smoke OK）。
- 新增 `v2_full_attnres_center_seed0.yml`：center v3 + CoordAtt（`dense_use_coordatt=true`；
  46.801M，smoke OK），用于对比 old full（seed0 val 0.2810）及确认 CoordAtt 交互。
- 队列 `experiments/queue_attnres_next.yaml` 含上述 2 runs（约 7h，val-only）；
  `pipeline/run_next_after_center.sh` 已准备，将在当前 `attnres_center_seeds_queue`
  结束后自动串行启动（单卡不并发）。

### 2026-12-31：v3/v4 确认结果

- **center 3-seed（val）**：0.3085 / 0.2764 / 0.2792 → **AP 0.2880 ± 0.0178**，AP50 0.6024，AP75 0.2525，APs 0.1751（best_ep 60/81/136）。
- **centermean 3-seed（val）**：0.2818 / 0.2813 / 0.2880 → **AP 0.2837 ± 0.0037**，AP50 0.5959，AP75 0.2495，APs 0.1293（best_ep 141/131/142）。
- seed 配对 ΔAP(center−centermean) = +0.0267 / −0.0049 / −0.0088：仅 1/3 为正，未达到预设“≥+0.5 个百分点且 2/3 配对为正”的门槛；center seed0 的 0.3085 是单 seed 离群，学到的 depth attention 仍未稳定优于均匀 center 混合（与 α 熵≈0.9998 一致）。
- **full center seed0**（center+CoordAtt，val-only）：0.3038 / AP50 0.6323 / AP75 0.2492 / APs 0.0946（best_ep 77）；单 seed 高于 old full seed0 0.2810 及 full 3-seed 均值 0.2887±0.0112，但无完整 control/多 seed，不能下结论。
- **Delta-AttnRes v4 seed0**（val-only）：0.2903 / AP50 0.5965 / AP75 0.2320 / APs 0.1398（best_ep 137）；与 AttnRes v1 均值 0.2869/ C0 0.2903 接近，无显著增益。
- 结论：中心化残差/差分候选本身可用（center_mean .2837 较稳定、center 均值 .2880），但当前单 query + 小 gate 的 depth softmax 仍未学出显著路由收益；下一步若继续，需对 full center 做多 seed + full centermean 对照确认 CoordAtt 交互，或转向 ConvGRU/write-gate 等机制；按 AI2_RECALL 当前均未访问 test。
