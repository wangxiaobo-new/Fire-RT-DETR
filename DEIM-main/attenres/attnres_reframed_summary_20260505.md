# AttnRes Reframed Summary 2026-05-05

## 1. 已验证锚点

当前可以作为正式结论依据的，不是所有实验目录，而是以下几类已经落地的锚点。

### 1.1 No-AttnRes fullcycle 训练锚点

文件锚点：

- `outputs/attnres_campaign_20260428_fullcycle/long_baseline_no_attnres/training_metric_summary/summary.md`

已确认结果：

- 150epoch train/test curve best bbox AP: `0.552640`
- final bbox AP: `0.552084`
- best epoch: `130`

这条锚点说明的是：当前项目里 No-AttnRes 这条 fullcycle 主参考线已经完整跑完，且其训练过程中的 best/final test AP 是明确存在的。

### 1.2 150epoch baseline validation 锚点

文件锚点：

- `outputs/deim_r50vd_dense_res_stable150/validation_summary.json`
- `outputs/deim_r50vd_dense_res_stable150/dense_res_pipeline_result.json`

已确认结果：

- validation bbox AP: `0.4555556342161921`
- 对应 resume: `best_stg2.pth`

这条锚点说明的是：仓里确实存在一条 150epoch baseline validation 摘要，不能再说成“不存在”。

但也要同时明确：

- 它对应的是 `deim_r50vd_dense_res_stable.yml`
- 它不是 `long_baseline_no_attnres` 那个 fullcycle 目录里的同一个产物

因此，`long_baseline_no_attnres` 的 fullcycle 训练锚点，与 `deim_r50vd_dense_res_stable150` 的 validation 锚点，应该被视为两条不同但都有效的 baseline 证据，而不是混成一个文件缺失问题。

### 1.3 当前 clean150 AttnRes 锚点

文件锚点：

- `outputs/attnres_recent1_partialsummary_sr1_clean_150epoch_20260504/clean_run_result.json`
- `outputs/attnres_recent1_partialsummary_sr1_clean_150epoch_20260504/validation_summary.json`

已确认结果：

- train best AP: `0.5608223953719118`
- train final AP: `0.5570325300106967`
- validation bbox AP: `0.5891244675928666`
- best epoch: `143`

这条锚点说明的是：当前 recent1 + partial summary + sr1 + bias1.2 的 clean150 AttnRes，已经有一条从头训练到 150epoch 且带独立 validation 的完整结果链。

## 2. 当前只是一般的主线

当前这条 clean150 AttnRes 主线，最多只能被描述为“现阶段一条完整、可复查、可继续迭代的主线”，不能被描述为“已经充分证明 AttnRes 结构胜出”。

原因不是它没有结果，而是它的可解释边界仍然不够干净：

1. `0.589124` 这条 validation，来自 `Dfinedecode_ResnetAtt_DCCA.yml` 下的 clean150 AttnRes 运行。
2. baseline 侧当前能直接打开的 150epoch validation 锚点 `0.455556`，来自 `deim_r50vd_dense_res_stable.yml`。
3. No-AttnRes fullcycle 那条 `0.552640 / 0.552084` 则是训练过程中的 best/final test AP 锚点，不是同一个 validation summary 文件。

所以，现阶段最稳妥的说法不是“AttnRes 已经赢了”，而是：

- 当前结构已经从“只有短训参考”推进到“有一条完整长训 + 独立验证锚点”。
- 但这还不足以把“结构 superiority”写成终局结论。
- 从研究判断上看，这条主线仍然只能算“一般”：它值得保留，但还没有达到可以封盘的程度。

## 3. 仍保留研究价值的失败分支

这里的“失败”，应理解为“当前实现版本不应升主线”，而不是“结构方向永久作废”。

### 3.1 `saliency_pool`

文件锚点：

- `outputs/attnres_recent1_saliencypool_sr1_10epoch/iteration_result.json`
- `outputs/attnres_mainline_review_20260501.md`

已知证据：

- 10epoch validation `0.085799`，优于 plain gap sr1 smoke `0.081822`
- 30epoch validation 退到 `0.223074`

保留价值：

- 它说明“保留空间选择性”的 score expression 方向不是空想，短程里确实能给出比纯 GAP 更强的信号。

当前结论：

- 这版 `saliency_pool` 会伤害长程优化，不应升主线。
- 但它留下的不是负资产，而是一个明确提示：下一步不该继续在纯全局池化家族里横向试错。

### 3.2 `external_memory_granularity=stage_partial_summary`

文件锚点：

- `outputs/attnres_recent1_externalpartial_sr1_10epoch/iteration_result.json`
- `outputs/attnres_mainline_review_20260501.md`

已知证据：

- 10epoch validation `0.087014`，高于 plain sr1 smoke `0.081822`
- 30epoch validation 跌到 `0.222442`

保留价值：

- 它说明 external memory granularity 确实是一个真问题，当前 `stage_output` 式外部记忆很可能过粗。

当前结论：

- 这版 stage-level partial-summary export 长程失败，不应升主线。
- 但它并没有否掉“external memory 需要更细粒度语义”这个判断，反而强化了这个判断。

### 3.3 `two-phase` under `latest-only`

文件锚点：

- `outputs/attnres_mainline_review_20260501.md`
- `outputs/attnres_internal_audit_20260501.md`

已知证据：

- 10epoch train fit 可升到约 `0.092`
- 30epoch validation 只有 `0.339476`

保留价值：

- 它证明 paper-style control flow 的对齐本身并不是坏事，至少它确实改变了路由行为。

当前结论：

- 在当前 `latest-only` 只保留一个 local partial summary 的设定下，这版 two-phase 还不足以转化成长程泛化提升。
- 因此这不是下一条主线，但也不应被写成“论文方向无效”；更准确地说，是“这版实现还没把论文语义真正跑起来”。

## 4. 下一步唯一优先方向

下一步不该再把精力分散到 `bias/no-bias`、`avgmax`、`saliency_pool` 这种同层级横向试错上。

唯一优先方向应当写成一件事：

**把当前视觉版 AttnRes 的候选表示与打分语义，从“stage-level + pooled surrogate”推进到更接近真实 block-level summary / partial block 的表达。**

更具体地说，这个唯一方向的核心不是再调一个超参，而是修正当前主线最关键的语义粗化：

1. external memory 现在仍主要是 stage-level adapter output，不够接近论文里的 block summary。
2. local/external candidate 的 score branch 现在仍依赖 pooled score feature，与论文里直接基于 block representation / partial block 的语义差距过大。

因此，真正该优先推进的不是“再试一个池化器”，也不是“再试一个 bias”，而是：

- 让 external candidate 更接近 block-level exported summary
- 让 scorer 更直接作用在更真实的 block/partial-block 表征上

这两点在研究上应被视为同一个优先方向，而不是两个并列支线，因为它们共同指向的是同一个根因：当前视觉实现把 AttnRes 的表示与路由语义都粗化了。

## 5. 最终口径

如果只保留一句结论，那应该是：

当前 AttnRes 已经有一条完整长训与独立验证的主线锚点，但这条主线仍然只是一般；之前那些失败分支不能一刀切判死，它们真正留下来的价值，是把下一步唯一优先方向收敛到“把视觉版 AttnRes 的记忆表示与打分语义做得更接近真实 block-level 结构”。