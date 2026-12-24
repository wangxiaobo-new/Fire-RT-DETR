# DHF 历史版本核对 + 视频流历史融合调研

> 日期：2026-12-19
> 目的：回答"代码里为什么有这么多 HistoryFusion 类、历次实验到底用了哪一版、
> 当前 paper_v2 实验是否用的是历史最优版本"，并补充视频流/时序领域的记忆融合调研。

## 1. 代码里所有 HistoryFusion 类与实际接线情况

文件 `DEIM-main/engine/backbone/PResNet_dense.py`：

| 类 / 位置 | 当前是否被 DenseBlocks 接线 | 说明 |
|---|---|---|
| `FixedQueryHistoryFusion` L411 | **是**（`dense_fusion_mode != 'conv'` 分支，即 `fixed_query`） | 每 block 一个伪 query + `key_norm`(RMSNorm2d) + 逐位置 softmax 加权历史；**注意：当前代码中 Branch B 的 `dw_conv`/`pw_conv` 被注释掉了，而旧 checkpoint 里存在这两个权重**，当前代码与旧 fixed_query 实验并不完全等价 |
| `ConvHistoryFusion` L489 | 否（死代码） | 早期纯卷积版本，`attn_scale/attn_bias + dw_conv`，无任何 config 引用 |
| `Conv_Channel_HistoryFusion` L565 | 否（死代码） | `dw_conv + conv fc1/fc2` 通道注意力版本；旧 `Conv_memory_fuse` checkpoint 的权重形状与它一致 |
| `Conv_Channel_HistoryFusion1` L637 / L686 | 否（死代码，且类名定义两次，后者覆盖前者） | 早期 `attn_scale/attn_bias + out_conv` 简化版，未发现 checkpoint 使用 |
| `Conv_Channel_HistoryFusion2` L736 | **是**（`dense_fusion_mode: conv` 分支） | 当前所有 `paper_v2` 配置（除新增 attnres pilot）使用的版本：GAP→LN→MLP→sigmoid 通道门控 + 残差 + 1×1 降维；无 `dw_conv` |
| `Conv_Channel_HistoryFusion3` L839 | 否（死代码） | Conv2 + 空间 `dw_conv` 分支的未完成版本 |
| `Soft_HistoryFusion` L895 | 否（死代码） | Conv2 的 GELU/LeakyReLU 激活变体，与 Conv2 参数 key 相同但未接线 |
| `AttnResHistoryFusion` L794（本次新增） | 是（`dense_fusion_mode: attnres`） | 新 pilot：逐像素 depth softmax + 零初始化 1×1 残差投影，搭配 `dense_memory_mode: replace` |

其它历史实现（均不在当前训练导入路径中）：

- `engine/backbone/history_fusion.py`：`HistoryDrivenFeatureAggregation`（由 CDFA 修改），
  仅在 PResNet_dense.py 顶部被注释掉 import，未使用。
- `engine/backbone/DMA.py`：`DWAModules` / `DenseBlocks`（`progressive_growth` /
  `explicit_memory`），早期 DWA 历史版本；旧 configs 仍引用但运行时不再走这条路径。
- `engine/backbone/Turedense.py`：`PResNet_true_dense` / `PResNet_latent_dense`，
  早期 true-dense / latent-dense 分支（旧 `deim_r50vd_true_dense2` 30 epoch val AP≈0.3816，
  早期实验后放弃）。
- `engine/deim/BlockAttnRes.py` + `presnet.py::PResNet_attnres`（L1523 起已被注释）：
  2026-05 前后尝试过的 AttnRes 分支；`attenres/*.md` 记录显示短程有信号但长程多数
  分支低于 no-AttnRes 基线（例如 30 epoch val 0.368–0.372 vs 基线 0.3867），
  且当前已不在导入/注册路径中。**这说明 AttnRes 方向以前已经试过一版，且当时未胜出。**

当前 backbone 导入锚点仍是 `engine/backbone/__init__.py` → `PResNet_dense.py`；
`presnet.py` 里的同名/旧实现不是运行时入口。

## 2. 旧实验 checkpoint 实际使用的融合版本（state_dict key 反推）

读取 `experiments/legacy_runs.csv` 对应 checkpoint 的 `state_dict` key 形状：

| legacy run | val best AP | 融合权重特征 | 对应实现 |
|---|---:|---|---|
| `Channel_memory_fuse3_MAL` | **0.5755** | `fc1/fc2` Linear + `norm_gap` + `out_conv`，无 `dw_conv` | **Conv_Channel_HistoryFusion2**（CoordAtt 在 `width+C_m` 上） |
| `Channel_memory_fuse3_MAL2` | 0.5533 | 同上 | Conv_Channel_HistoryFusion2（同架构，不同训练） |
| `Conv_memory_fuse` | 0.5528 | `dw_conv` + `fc1/fc2` 为 Conv2d + `out_conv` | 旧 `Conv_Channel_HistoryFusion`（当前未接线）；含旧 stage-level fusion 参数 |
| `Densememory_base_interfuse_stageall_freeze_at=-1(_2)` | 0.5503 / 0.5654 | `block_queries` + `key_norm` + `dw_conv` + `pw_conv` | 旧版 FixedQueryHistoryFusion（含空间分支） |
| `haveDensememory_interfuse` / `_Vnorm` / `_Vnorm_scoreA_detachT` | 0.5556 / 0.5496 / 0.5589 | `block_queries` + `key_norm`（部分有 `dw_conv/pw_conv`） | 旧 FixedQueryHistoryFusion 变体 |
| `haveDensememory_interfuse_Vnorm_detachT` | 0.0005 | 同上 | 训练失败（detach 版） |
| `deim_r50vd_dense_partial_group_memory_s45_nofreeze_norm` | 0.5349 | 无标准 fusion key（DWA/partial group） | 早期 DMA/DWA 分支 |
| `deim_r50vd_true_dense1/2` | 0.00001 / 0.3816 | 无 fusion key（TrueDenseBlocks） | 早期 Turedense 分支 |
| 无 fusion key 的 runs（baseline/DCCA/DFT 等） | 0.53–0.56 | 0 fusion keys | 未用 DHF（`deim_rtdetr_PResNet_150_new` 0.5313、`dfinedecode_PResNet_DFT_freeze_at=-1` 0.5595 等） |

**结论 1**：历史旧实验中表现最好的完整模型是
`Channel_memory_fuse3_MAL`（val AP 0.5755，best_epoch 135），
它使用 **Conv_Channel_HistoryFusion2 + CoordAtt + MAL**。

## 3. 当前 paper_v2 实验是否用的就是"最优版本"？

**是。** 用 `YAMLConfig('DEIM-main/configs/paper_v2/v2_full_seed0.yml')`
构建当前完整模型并对比 `outputs/Channel_memory_fuse3_MAL/best_stg2.pth`：

- 两者 `state_dict` key 数均为 **970**，无 missing / unexpected key；
- 所有参数 shape **完全一致（shape_diff=0）**；
- 当前 full 模型中 `DenseBlocks` 的 fusion 实例为
  `Counter({'Conv_Channel_HistoryFusion2': 7, 'NoneType': 7})`
  （7 个 block 用 Conv2，Block0 无 fusion）。

也就是说：**paper_v2 的 full/DHF 配置（`dense_fusion_mode: conv`）与旧最优模型
`Channel_memory_fuse3_MAL` 是同一种 DHF 实现与架构**（Conv_Channel_HistoryFusion2，
concat memory + CoordAtt）。不同之处是 paper_v2 换了 clean_split_v2、
pretrained=False、统一显式 freeze 记录并重训 seed0；不是误用了别的死代码版本。

**但要注意两点**：
1. 旧 `Channel_memory_fuse3_MAL` 的 0.5755 是旧 val 集（有泄漏风险）上的 best；
   新的 clean_split_v2 下它与 base 的差异需要重新评估；seed0 已经显示
   `v2_full_seed0` 0.2810 并没有超过 base 多少，DHF 无 CoordAtt 时 ≈ base。
2. 当前代码里 `FixedQueryHistoryFusion` 的 Branch B 被注释掉，与旧
   `haveDensememory_interfuse*` checkpoint 不完全一致（历史代码漂移），
   如果以后要复现旧 fixed_query 结果，需要按 checkpoint 形状恢复 `dw_conv/pw_conv`
   （或直接以旧 checkpoint/log 为准，不重训）。

## 4. 视频流/时序领域的历史融合机制调研

用户指出应看视频流领域的 history fusion。补充调研如下（均为机制类比，非同一任务）：

| 领域/代表方法 | 历史记忆机制 | 对 DHF 的借鉴 |
|---|---|---|
| 视频目标分割 STM（2019） | 所有历史帧的 key/value 与当前帧做 dense affinity + softmax 加权读取（space-time memory） | 历史不 concat 成通道，而是做**按位置的 key-value 读取**；我们的 `AttnResHistoryFusion` 就是这种逐像素深度 mem 读取的 CNN 版 |
| STCN（2021） | key 只取 appearance，匹配用 L2 距离；mask 只进 value | key/value 解耦 + 距离度量更鲁棒；可把 query-key 打分换成 L2/cosine 或加温度 |
| XMem（2022） | 三层记忆：GRU sensory memory（帧间平滑）→ working memory → 压缩 long-term memory（周期性巩固）；anisotropic L2 | **分层记忆 + 周期压缩**；块历史也可分“最近 block”和“汇总记忆”，避免所有历史同等膨胀 |
| Cutie（2024） | 顶层 object-level queries + 底层 pixel memory，top-down 读取 | 对象级 query 对纯 CNN 检测重；可借鉴“查询先读摘要再细化”而非全像素交互 |
| VOD 综述（J. Imaging 2025） | 记忆库、循环状态、temporal attention、图聚合、多帧融合；FGFA（光流对齐）、MEGA（全局-局部记忆）；趋势是**简化/冗余掩码/多帧 query 聚合** | 记忆融合不要越来越重；冗余/相关性掩码、轻量门控优先 |
| VIS：IDOL / VITA / LOMM / TQP | IDOL 用 memory bank embeddings + 时间加权 softmax + confidence；VITA 关联跨帧 object queries；LOMM 用 latest object memory 避免 momentum 混合污染；TQP 用 GRU 传播 query 状态并 **detach 截断长程梯度** | 对 DHF：**检测/片段级可靠性门控**、写回前过滤不可靠历史、history_detach=True 控制长程梯度 |
| 视频流 ConvGRU/ConvLSTM 类 | ConvGRU 更新门 `z_t=σ(Conv([x_t,h_{t-1}]))`，`h_t=(1-z_t)⊙h_{t-1}+z_t⊙tanh(Conv([x_t,r_t⊙h_{t-1}]))`；比 ConvLSTM 便宜；2026 的 Visibility-Gated ConvGRU / SIGMA-Lane 强调**用可见性/污染检测门控写回**，避免错误当前帧覆盖历史记忆 | 可把 DHF 的“历史 concat + SE/softmax”换成 **递归门控 memory state**（每 block 更新一次）；用当前块特征写回时加 gate，或将污染/低相关特征挡在记忆之外 |
| XMem/LLNL 2024 批评 | 固定间隔把每帧写入 working memory 会把无关/场景切换帧混入；建议 affinity 分类器决定是否写入 | 对应 DHF 的每个 block 都无条件写入 `mem_i`：可学习一个 **write gate**，只在当前 block 与历史相关/可靠时写入 |

### 4.1 与当前 DHF / 新 pilot 的关系

- 当前 `Conv_Channel_HistoryFusion2` 是 **通道级静态 SE 门控**，既没有按像素读取历史，
  也没有 write gate；与视频 memory bank 的输入相关读取差别很大。
- 本次新增的 `AttnResHistoryFusion` 本质上是 **STM/STCN 式逐像素 key-value 读取**
  （query per block + RMSNorm key + softmax over depth + zero-init residual），
  与视频记忆读取同源；同时加了 identity 初始化和 replace memory 来消除容量混杂。
- 视频文献给出的两个**下一步轻量候选**（若当前 pilot 仍不理想时再上，避免一次混改）：
  1. `dense_fusion_mode='convgru'`：用 ConvGRU 式更新替代 softmax 全历史读取，
     `h_i = (1-z_i)*h_{i-1} + z_i*ẑ_i`，z 零/恒等初始化，参数量小、无额外 concat 通道；
  2. 在 `AttnResHistoryFusion` 加 **write/relevance gate** 或 top-k（XMem/LLNL 思路），
     过滤低相关/噪声历史；并测试 `dense_history_detach=True`（TQP 的截断思路）。
- 旧的 `fixed_query` 伪 query 方案（旧 FixedQueryHistoryFusion）本质上也是逐位置
  softmax 读取，但旧实验 best val 约 0.565 < Conv2 的 0.5755；本次 AttnRes pilot 在
  clean_split_v2 + replace/zero-init 条件下重新检验这一方向。

## 5. 参考链接（视频流部分）

- J. Imaging 2025 video object detection 系统综述：<https://www.mdpi.com/2313-433X/12/9/419>
- STM/STCN/XMem/Cutie VOS 记忆线（综述/论文摘要）：
  <https://www.sciencedirect.com/science/article/pii/S0031320325004236>（VIS survey）
- LOMM（2025 latest object memory）：<https://pmc.ncbi.nlm.nih.gov/articles/PMC13138522/>
- Visibility-Gated ConvGRU（2026）：<https://www.scitepress.org/Papers/2026/144227/144227.pdf>
- SIGMA-Lane（2026，streaming memory/contamination）：<https://export.arxiv.org/pdf/2608.16338>
- 本项目旧 AttnRes 记录：`DEIM-main/attenres/attnres_mainline_review_20260501.md`、
  `attenres_reframed_summary_20260505.md`、`attenres_training_handoff_20260505.md`
