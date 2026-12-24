# AttnRes 下一步结构改动方案 (2026-05-05)

## 0. 核心共识回顾

根据最新的复盘结论，不再进行同一维度的轻度横向试错（如更换全局池化类型、调节 Bias），下一步唯一优先方向是：**把当前视觉版 AttnRes 的记忆表示与打分语义，从“stage-level + pooled surrogate”真正下推到更接近原论文的 block-level summary 与保留空间信息的打分机制。**

主要拆解为两项具体的结构重构：**点积空间化（Spatial Score Logic）** 与 **外部记忆块级化（Block-Level External Memory）**。

但在真正动手前，还需要先补一个实现前提：

- 当前 live 的 `engine/deim/BlockAttnRes.py` 中，`BlockInputAttnRes.forward()` 已经固定走 `_prepare_two_phase_history()` + `_aggregate_two_phase_history()` 的 two-phase 路径。
- 而此前最强的 30epoch 参考线 `sr1 validation=0.371911`，是旧 one-softmax 参考线，不是当前 live two-phase 代码路径的结果。

因此，**下一步第一件事不是直接改 spatial scorer，而是先把 merge path 做成可切换的实验开关**，否则会把“打分语义改动”和“two-phase 回归”绑在一起，导致结果无法解释。

---

## 0.5 先做的实验解耦：恢复可切换 merge mode

### 0.5.1 为什么必须先做

当前 live 路径里：

- `BlockInputAttnRes.forward()` 固定调用 `_prepare_two_phase_history()` 和 `_aggregate_two_phase_history()`。
- backup 基线 `backups/attnres_baseline_20260429_step1/engine/deim/BlockAttnRes.py` 中的 `BlockInputAttnRes.forward()` 则是旧 one-softmax：先逐候选点积得到 logit，再直接 `softmax(dim=0)` 做候选加权。

而实验结论已经说明：

- 旧 one-softmax `sr1` 30epoch validation 是 `0.371911`
- 首版 two-phase `bias=1.2` 30epoch validation 只有 `0.339476`

这意味着如果不先拆开 merge mode，直接在当前 live two-phase 上改 spatial scorer，最后结果无论升降都无法回答：

- 是 spatial scorer 起作用了，还是 two-phase 继续拖后腿
- 是 scorer 语义改好了，还是 merge path 在制造回归

### 0.5.2 具体怎么做

第一步先在 `engine/deim/BlockAttnRes.py` 里给 `BlockInputAttnRes` 增加一个显式配置：

- `history_merge_mode='one_softmax' | 'two_phase'`

最小实现方式：

1. 在 `BlockInputAttnRes.__init__` 中新增 `history_merge_mode` 参数，默认先设为 `one_softmax`，以便恢复最近最强参考线。
2. 把 backup 里的旧 one-softmax `forward` 逻辑抽回 live 文件，形成一个私有函数，例如：
   - `_aggregate_one_softmax_history(...)`
3. 保留当前 two-phase 逻辑作为：
   - `_aggregate_two_phase_history(...)`
4. 在 `forward()` 中根据 `history_merge_mode` 分发。
5. 在 `engine/backbone/presnet.py` 的 `PResNet_attnres` 与 `AttnResStageWrapper` 构造路径上透传这个配置。

这样做的目的不是回退路线，而是**先恢复一个干净的结构对照底座**，让 Step 1 的 spatial scorer 可以先只对 one-softmax 参考线生效，再决定是否同步移植到 two-phase。

---

## 1. 结构重构一：打分点积“空间化” (Spatial Score Logic)

### 1.1 当前瓶颈
当前在 `engine/backbone/presnet.py` 中：

- `_build_score_feature()` 统一把 `[B, C, H, W]` 特征图压成 `[B, C]`
- `_make_history_state()` 与 `_make_partial_summary_state()` 都直接调用这个函数
- `BlockInputAttnRes.forward()` 再拿这个 `[B, C]` 与静态 `pseudo-query` 做点积

这导致目标检测严重依赖的空间证据在打分前就被丢掉。此前的 `saliency_pool` 试图用更复杂的池化缓解，但长程依然崩盘，说明**提前全局池化**这条路走不通。

### 1.2 改造方案
将“先全局池化，再点积”改为“**先做空间位置上的 query-response 计算，再对空间响应图做聚合**”。这更贴近论文中 block representation 直接参与打分的语义。

**具体实施路径：**
1. **修改 `engine/backbone/presnet.py` 中的 score_feature 生成语义：**
   * `_make_history_state()` 和 `_make_partial_summary_state()` 不再调用 `_build_score_feature()` 产出最终打分向量。
   * 新增一个与 `feature` 解耦的 score 分支字段，例如让 `score_feature` 直接保留 `[B, C, H, W]`。
   * `_build_score_feature()` 这一层不再承担“最终压缩成向量”的职责，而是只保留给兼容旧模式使用，或拆成 `_build_pooled_score_feature()`。

2. **修改 `engine/deim/BlockAttnRes.py` 中的 score projection：**
   * 当前 `_project_for_score()` 实际上只是 `x[..., ::self.score_reduction]`，在 2D `[B, C]` 上它等价于按通道抽样；如果直接喂 4D `[B, C, H, W]`，它会错误地切到最后一维 `W`，不能直接复用。
   * 因此必须把 `_project_for_score()` 重写成按通道工作的版本：
     - 简单版：2D 时用 `x[:, ::r]`，4D 时用 `x[:, ::r, :, :]`
     - 更稳妥版：直接引入独立的 `score_proj_conv = nn.Conv2d(channels, score_dim, 1, 1)`

3. **把 query 从向量点积改成空间响应图：**
   * 当前 `block_queries[block_index]` 是 `[score_dim]`
   * 保持参数本体不变，但在计算时 reshape 成 `[1, score_dim, 1, 1]`
   * 对每个候选 score map 做：
     $$
     S = \sum_c Q_c \cdot X_c
     $$
     其中 $X \in \mathbb{R}^{B, C', H, W}$，输出 $S \in \mathbb{R}^{B, H, W}$

4. **把候选 logit 的聚合从“先池化再点积”改成“先响应图再聚合”：**
   * 最保守的第一版不要再引入新的 saliency 逻辑。
   * 直接用：
     - `spatial_logit = response_map.flatten(1).mean(dim=1)`
   * 这样只改“池化时机”，不改“聚合家族”，可以最大限度把实验变量压到一个。

5. **同步改诊断日志，避免 shape 不匹配：**
   * 当前 `AttnResDiagnosticLogger.log()` 里 `query_cosine` 默认拿 `[B, C]` query 去比 `[B, C]` normalized_scores。
   * 一旦 score_feature 变成 4D，这里会 shape mismatch。
   * 第一版应改成记录：
     - projected score map 的 RMS
     - response map 的 RMS
     - pooled spatial logit 的统计量
   * 不要强行保留旧的 `query_cosine` 指标。

### 1.3 Step 1 为什么先做这一步

这里明确回看了前面的实验：

- plain `sr1` 10epoch validation 是 `0.081822`
- `avgmax` 10epoch validation 是 `0.071354`
- `saliency_pool` 10epoch validation 是 `0.085799`
- 但 `saliency_pool` 30epoch validation 直接掉到 `0.223074`

这组结果说明：

1. 纯全局池化家族横向更换本身不是主解，`avgmax` 已经证明了这一点。
2. 带一点空间选择性的 descriptor 短程能起效，说明“score branch 看见什么”确实重要。
3. 但把空间选择性直接做成另一个池化器会带来明显优化脆弱性，`saliency_pool` 已经证明了这一点。

所以 Step 1 不是继续发明新的池化器，而是把**池化发生的位置后移**，让空间信息先参与 query-response，再做最朴素聚合。这一步有明确的旧实验依据，不是拍脑袋。

---

## 2. 结构重构二：外部记忆“块级化” (Block-Level External Memory)

### 2.1 当前瓶颈
当前 Stage 3 看到的跨阶段前序外部记忆，是在 `PResNet_attnres._build_external_memory_bank()` 中由 `attnres_external_memory_adapters` 先经过 `ConvNormLayer(1x1)` 适配后再入库的。真正被 `_collect_stage_external_memory_source()` 传进去的源，要么是：

- `stage_output`
- 要么是单个 `last_external_export_state`

这意味着当前 external memory 仍然是 stage-level 代理，而不是更接近论文语义的 block-level summary。

### 2.2 改造方案
如果继续使用 cross-stage memory，外部记忆的粒度不应是 Stage 层级的代理（stage output），而应该是**跨阶段直接导出并适配的上一个 Stage 的 Partial Block Summary 或真正的主干 Block 输出**。

**具体实施路径：**
1. **先把 external source 类型从“单一快照”改成“可配置来源”：**
   * 在 `AttnResStageWrapper` 中新增一个可导出的字段，例如：
     - `last_external_export_state`
     - `last_block_export_state`
     - `final_partial_summary_export_state`
   * 第一版不用真的导出整段 block 序列，只要先把“最终 partial summary”与“stage output”明确拆成不同源即可。

2. **重写 `_collect_stage_external_memory_source()`：**
   * 让它根据 `attnres_external_memory_granularity` 返回明确来源，例如：
     - `stage_output`
     - `stage_partial_summary`
     - `stage_final_block`
   * 不再把所有更细粒度尝试都塞进一个 `last_external_export_state` 里。

3. **把 adapter 和 source 语义解耦：**
   * 当前 `attnres_external_memory_adapters` 只按 target/source stage 建一个 `ConvNormLayer`
   * 这可以先保留，不需要第一步就推翻
   * 但 diagnostic payload 里要显式记录：
     - source 来自 `stage_output` 还是 `final_partial_summary`
     - adapter 前后的 RMS 与空间尺寸变化

4. **第二阶段再决定是否把 adapter 从 `ConvNormLayer` 分拆成更轻的 memory-only adapter：**
   * 这一步不必和 Step 2 首版强绑定
   * 因为前面的实验已经说明，当前更大的问题首先是 source granularity，而不是 adapter 形式本身

### 2.3 Step 2 为什么这样排

这里明确回看了前面的 external-memory 实验：

- plain `sr1` 10epoch validation 是 `0.081822`
- `stage_partial_summary` external export 的 10epoch validation 升到 `0.087014`
- 但 30epoch validation 掉到 `0.222442`

这组结果说明：

1. external memory granularity 不是伪问题，短程确实有正信号。
2. 但当前这版 stage-level partial-summary export 仍然太粗，或者优化上太脆。
3. 因此下一步应该做的是“把 source 定义和导出机制拆清楚”，而不是继续对现有 `last_external_export_state` 做小修小补。

---

## 3. 分步落地方案 (Implementation Steps)

### Step 0: 先恢复可比较的 merge path
* **涉及文件**：`engine/deim/BlockAttnRes.py`，`engine/backbone/presnet.py`
* **目标**：增加 `history_merge_mode`，恢复旧 one-softmax 参考线，同时保留 two-phase。
* **验证点**：10epoch smoke 至少能回到 plain `sr1` 量级，再继续后续结构实验。

### Step 1: 空间打分器适配 (Spatial Scorer)
* **涉及文件**：`engine/deim/BlockAttnRes.py`，`engine/backbone/presnet.py`
* **目标**：不添加 gate，不添加 residual_mlp，不引入新的池化家族，只改变 GAP 的发生时机：**从“前置于 query 点积”挪到“query-response 之后”**。
* **验证点**：先在 `history_merge_mode=one_softmax` 下运行 10epoch smoke，观察 validation 是否至少不弱于 plain `sr1` smoke `0.081822`，并且 train best 仍保持在可训练区间。

### Step 2: 细粒度记忆下推 (Block Memory Export)
* **涉及文件**：`engine/backbone/presnet.py`
* **目标**：重写 `_collect_stage_external_memory_source` 与导出状态组织方式，让 external source 明确区分 `stage_output` 与 `final_partial_summary`，而不是继续依赖单一 `last_external_export_state`。
* **验证点**：先在 10epoch 下验证是否能稳定复现 short-run 正信号，再推进 fair 30epoch。

### Step 3: 长程复验 (Fair Verification)
* 一旦 Step 1 和 Step 2 都拿到干净 short-run 信号，运行一轮不带 bias_1.2 强加干预的洁净 30epoch `long_attnres_structural_fix`。
* **主比较对象**：plain `sr1` 30epoch validation `0.371911`
* **及格线**：No-AttnRes epoch29 validation `0.386657`
* **解释顺序**：
  1. 先看是否超过旧 AttnRes 最强参考线 `0.371911`
  2. 再看是否真正越过 No-AttnRes `0.386657`

---

## 4. 本方案明确回看了哪些旧实验

这份方案不是只基于当前代码直觉，而是明确回看了三组旧实验：

1. **plain sr1 vs avgmax vs saliency_pool**
   - 目的：判断问题到底在“池化器种类”还是“池化时机”
   - 结论：`avgmax` 不够，`saliency_pool` 短程有效但长程崩，说明该改的是 score 语义，不是再换一个池化器。

2. **plain sr1 vs stage_partial_summary external export**
   - 目的：判断 external memory granularity 是不是假问题
   - 结论：10epoch 有正信号，30epoch 崩，说明方向对，但这版实现太粗。

3. **plain sr1 vs two-phase**
   - 目的：判断当前 live merge path 能不能直接当底座继续叠改动
   - 结论：不能。因为 two-phase 当前就是一个已知回归面，所以必须先把 merge mode 解耦。