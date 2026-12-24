# AttnRes 训练交接摘要 2026-05-05

## 1. 当前唯一研究目标

唯一重点仍然是模型结构，不是训练花活。

判定标准也已经固定：

- 最终要看完整长程训练和独立 validation mAP。
- 短程 30epoch 只用于 smoke、筛分支、看是否值得继续。
- 用户明确要求加入注意力残差后的模型要有精度提升。

## 2. 当前最重要的已验证锚点

### 2.1 Step 1 空间打分器分支已经跑通

目标定义：把 score branch 从先 GAP 到 [B, C] 再打分，改成先保留空间响应，再聚合打分，也就是 spatial_gap 路线。

已验证文件：

- outputs/attnres_step1_spatialgap_one_softmax_30epoch_20260505/step1_spatialgap_report.md
- outputs/attnres_step1_spatialgap_one_softmax_30epoch_20260505/validation_summary.json

确认结果：

- 30epoch 训练 best AP: 0.4612474915648714
- 30epoch 训练 final AP: 0.4533008771256425
- 独立 test/validation 摘要里的 bbox AP: 0.46710501129798876
- 对应 resume checkpoint: outputs/attnres_step1_spatialgap_one_softmax_30epoch_20260505/best_stg2.pth

这条线的实验配置是：

- history_merge_mode = one_softmax
- score_feature_mode = spatial_gap
- external_recent_stages = 1
- external_recent_stage_bias = 1.2
- score_reduction = 1

### 2.2 当前最强、最完整的 AttnRes 长程主线是 clean150

已验证文件：

- outputs/attnres_recent1_partialsummary_sr1_clean_150epoch_20260504/clean_run_result.json
- outputs/attnres_recent1_partialsummary_sr1_clean_150epoch_20260504/validation_summary.json

确认结果：

- 150epoch 训练 best AP: 0.5608223953719118
- 150epoch 训练 final AP: 0.5570325300106967
- best epoch: 143
- 独立 test/validation bbox AP: 0.5891244675928666
- 对应 resume checkpoint: outputs/attnres_recent1_partialsummary_sr1_clean_150epoch_20260504/best_stg2.pth

这条线在 clean_run_result.json 里能直接看到完整 override，当前可视作已验证主线配方：

- DEIM.backbone = PResNet_attnres
- attnres_stages = [2, 3]
- attnres_cross_stage_memory = True
- attnres_local_history_mode = latest-only
- attnres_external_recent_stages = 1
- attnres_external_recent_stage_bias = 1.2
- attnres_score_reduction = 1
- attnres_log_weights = False
- attnres_log_diagnostics = False
- epoches = 150
- stop_epoch = 150
- checkpoint_freq = 15
- print_freq = 200

### 2.3 当前存在但本次未复核的历史锚点

以下信息来自现有总结和 repo memory，但我这次没有在工作区里重新打开同路径文件，不应当当作本次硬锚点使用：

- no-AttnRes fullcycle 150epoch 训练 best/final AP 约 0.552640 / 0.552084
- 早先总结里提到的 deim_r50vd_dense_res_stable150 validation 路径，这次没有在当前工作区复核到，但是验证集mAP为0.606

如果后续 agent 要做严格对照，应该重新在工作区里搜 baseline 文件，而不是直接复用旧口径。

## 3. 结构结论，哪些方向值得继续，哪些已经证伪

### 3.1 当前唯一优先方向

后续如果继续做结构研究，唯一优先方向应该收敛到一句话：

把当前视觉版 AttnRes 的候选表示和打分语义，从 stage-level 加 pooled surrogate，推进到更接近真实 block-level summary 或 partial block 的表达。

也就是两件事其实是同一个根因：

- external memory 现在仍偏 stage-level adapter output，语义太粗。
- local 或 external candidate 的 score branch 仍大量依赖 pooled score feature，空间和块级语义损失过大。

### 3.2 已证实值得保留的判断

- recent-stage bias 是有效干预，但它更像 routing prior，不是结构根治。
- external_recent_stages = 1 证明“只保留最近外部 stage”这个约束方向可训练、可收敛。
- spatial descriptor 路线不是空想。至少说明“保留空间选择性”的 scorer 表达有研究价值。
- Step 1 的 spatial_gap 已经证明实现可跑通，而且短程和独立摘要都不很糟糕。

### 3.3 已经不该再升主线的方向

- avgmax score feature: 不值得作为默认 score expression 继续推。
- saliency_pool: 10epoch 有短程收益，但 30epoch 长程明显伤优化，不应升主线。
- external_memory_granularity = stage_partial_summary: 10epoch 有信号，30epoch 明显掉队，说明方向对但当前实现过粗，暂时保留。
- two_phase 在 latest-only 主线上：控制流更像论文，但没有转化成更好的 long-run detection 泛化，当前不该当主线。

## 4. Step 1 的实际代码落点

这次结构改动已经落在下面两个核心文件：

- engine/backbone/presnet.py
- engine/deim/BlockAttnRes.py

已知变化：

- presnet.py 新增 attnres_score_feature_mode = spatial_gap
- BlockInputAttnRes 现在同时支持 2D pooled score feature 和 4D spatial score feature
- 主检测前向的真实控制路径是 AttnResStageWrapper -> BlockInputAttnRes
- 不要把同文件中的通用 BlockAttnRes 误当成主线真实控制路径

## 5. 可直接复用的训练入口

### 5.1 Step 1 30epoch runner

文件：

- tools/experiments/run_attnres_step1_spatialgap_30.py

这个 runner 已经把短训友好的 schedule 和 AttnRes override 串起来了，默认就是：

- use_amp = True
- warmup_iter = 800
- flat_epoch = 20
- no_aug_epoch = 3
- train_dataloader.collate_fn.stop_epoch = 24
- train_num_workers = 4
- val_num_workers = 2
- history_merge_mode 默认 one_softmax
- score_feature_mode 默认 spatial_gap

这个入口适合做 30epoch smoke 或结构筛选。

### 5.2 clean150 主线配方来源

虽然 repo memory 曾提到一个专门的 clean150 restore 配置和 runner，但这次实际核对时：

- tools/experiments/run_attnres_recent1_clean_150.py 当前是空文件
- memory 里提到的 Dfinedecode_ResnetAtt_DCCA_clean150_restore.yml 这次没有在工作区搜到

所以后续 agent 如果要复现 clean150，不要假定存在一个现成的 restore 入口。应优先以以下文件为真实来源：

- outputs/attnres_recent1_partialsummary_sr1_clean_150epoch_20260504/clean_run_result.json
- 其中的 overrides 列表就是目前最可靠的长程主线配方

## 6. 当前配置文件状态

当前编辑中的主配置文件是：

- configs/deim_rtdetrv2/Dfinedecode_ResnetAtt_DCCA.yml

从附件内容看，里面的长程 schedule 已经是 150epoch 版，而不是 30epoch 版：

- epoches = 150
- stop_epoch = 150
- warmup_iter = 8000
- flat_epoch = 140
- no_aug_epoch = 20
- train_dataloader.collate_fn.stop_epoch = 130

但要注意一件关键事实：

- 这个 yml 本体并不完整承载所有 AttnRes 结构配置。
- 当前很多 AttnRes 结构设置实际上是通过 runner 或 override 注入的。
- 所以后续 agent 不要只看 yaml 表面字段，就以为它已经完整表达了实验结构。

## 7. 训练与工程上的坑

### 7.1 短训不能直接拿长程配方生跑

这是已经踩过的坑：

- 如果把 150epoch 配方直接拿去跑 10 或 30epoch 对照，warmup_iter 和 flat_epoch 会覆盖整个实验窗口，结论失真。
- 某些老 runner 默认还不带 use_amp，会进一步让短训对照失真。

### 7.2 dataloader 是明确瓶颈

repo memory 已确认：

- 默认 num_workers = 0 会明显拖慢训练
- engine/data/dataloader.py 底层就是 torch.utils.data.DataLoader
- yaml 里可以安全加 pin_memory、persistent_workers、prefetch_factor

### 7.3 evaluation 每 epoch 都跑

repo memory 已确认：

- engine/solver/det_solver.py 每个 epoch 都会做 evaluation
- 所以 validation 吞吐会显著影响总 wall-clock

### 7.4 当前恢复 checkpoint 的可靠做法

这次实际能复核到的 checkpoint 路径是 best_stg2.pth，而不是 last.pth：

- Step 1 分支 validation_summary.json 里记录的是 best_stg2.pth
- clean150 validation_summary.json 里记录的也是 best_stg2.pth

因此后续 agent 如果要继续验证或恢复，优先检查 best_stg2.pth 是否存在，不要先假设 last.pth 一定存在。

## 8. 给下一个 agent 的推荐工作顺序

如果目标是继续把结构做强，而不是重复已有工作，建议按这个顺序：

1. 先把 clean150 的 overrides 当成当前最可信主线，而不是从空白 yaml 重新猜结构。
2. 如果做新结构改动，先挂在 Step 1 的 30epoch runner 上做公平 smoke。
3. 只保留能通过独立 validation summary 落地的结果，别只看 log 里的 train best。
4. 如果新分支短程成立，再推进到 150epoch，并用独立 validation 或 test summary 收口。
5. 结构方向优先做 block-level summary 或 partial-block 语义对齐，不要再横向扫 avgmax、bias sweep、saliency_pool 这类已知低优先级分支。

## 9. 一句话总结

当前最可靠的主线不是“所有 AttnRes 都有效”，而是：clean150 这条 AttnRes 已经有完整长程和独立 validation 锚点；Step 1 的 spatial_gap 也已经证明可运行且短程不弱。下一步最该做的不是继续调 bias 或池化器，而是把 external memory 和 scorer 的语义推进到更接近真实 block-level 表达。