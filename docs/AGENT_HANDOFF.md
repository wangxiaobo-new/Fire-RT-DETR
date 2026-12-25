# Agent 交接与已核实事实（AGENT HANDOFF）

> 更新日期：2026-12-17
> 用途：让后续接手的 agent 不重复排查代码/数据/评估问题，直接知道：
> 1) 仓库远端与推送方式；2) 论文三模块与代码的精确映射；3) 已经核实的审计结论与证据路径；
> 4) 已知坑与下一步顺序。
>
> 权威流程文件仍是：`CLAUDE.md`（项目硬性约束）、`revision/REVISION_PLAN.md`（返修总表）、
> `revision/EXPERIMENT_MATRIX.md`（实验矩阵）、`experiments/README.md`（流水线用法）、
> `PROJECT_STRUCTURE.md`（目录与 freeze 配置）。本文件是**补充的实证交接记录**。

---

## 1. 仓库、远端与推送

- 工作区根目录 `/home/wxb/mamba-main` 是统一 git 仓库，主分支 `main`。
- `origin`（HTTPS）：
  `https://git.at.lineskys.com:2678/Wangxiaobo/Fire-RT-DETR.git`
  - 仓库当前在 Forgejo 上是 `private=false`（公开）；如需私有请用户在网页 Settings 修改。
  - 通过 API 确认当前账号对仓库有 admin/push 权限。
- SSH 地址 `ssh://git@10.111.0.106:2222/Wangxiaobo/Fire-RT-DETR.git` 在这台机器**不可达**
  （WSL 与 Windows 主机 ping/TCP 2222 均超时；域名 `git.at.lineskys.com` 解析到公网
  `144.7.12.81`，该 IP 只开放 `2678` HTTPS）。不要再浪费时间切 SSH。
- 认证方式（勿把 token 写入任何被跟踪文件或输出到终端）：
  - 用户提供的 token 存在 `/root/.forgejo_token`（`chmod 600`）。
  - 本仓库 `.git/config` 已配置 repo-local credential helper：
    读取 `/root/.forgejo_token` 并返回 `username=Wangxiaobo`；因此在本仓库直接
    `git push origin main` 即可（这是本地 `.git/config`，不会入库）。
  - 若 token 失效：请用户在 Forgejo → Settings → Applications → Access Tokens
    新建 token（scope 需 `write:repository` + `read:repository`），更新
    `/root/.forgejo_token` 即可；若文件不存在，先问用户，不要猜测或扫描系统凭据。
  - 若需要以其他用户（非 root）运行 git，需把 token 文件放到该用户可读的位置。
- 已推送的基线：
  - `main` 分支与 tag `baseline-20261217` 已推送到远端；`baseline-20261217` 指向
    `d49889f`（整理前的完整工作区快照，包含此前 341 个未提交改动对应的状态）。
  - 原 `DEIM-main/.git` 仅含上游 DEIM 历史，已移至 `.archive/DEIM-main.upstream.git`
    （忽略目录，不参与跟踪），原上游 HEAD 记录在 `.archive/DEIM-main.migration.info`。
- 大文件忽略规则见根目录 `.gitignore`：`*.pth/*.pt/*.so/*.pdf/zip`、`outputs/`、
  `VMamba/`、`datasets/`、`.venv/`、`wheels/`、可视化缓存等不入库；历史实验日志保留在
  磁盘并汇总到 `experiments/legacy_runs.csv`。
- 提交规则：
  - 小步提交，一次逻辑改动一个 commit；commit message 关联审稿编号（如 `R1-4`）。
  - 配置只增不改：新实验配置放 `DEIM-main/configs/paper_v2/`，文件名带版本/seed。
  - 不要提交权重、数据集、大日志、`.claude/`、`.aris/` 本地状态、`/root/.forgejo_token`。
  - 推送前先 `git status --short` 确认干净；推送后 `git status -sb` 确认 `## main...origin/main`。

---

## 2. 环境与算力（本机）

- WSL2，单卡 **NVIDIA RTX 5070 12GB**，16 CPU，23GB RAM；**训练必须串行**（单卡显存有限）。
- 可用 Python：`python3`（conda env `mambavision`，torch 2.8.0+cu128，CUDA 可用）；
  `.venv/bin/python` 当前不可执行，不要使用。
- 训练入口：`python3 pipeline/run_queue.py --queue experiments/queue.yaml`
  （建议 `tmux` 内运行；已完成 run 会自动跳过，可重复执行续跑）。
- 耗时参考（`outputs/Channel_memory_fuse3_MAL/log.txt`，旧 150 epoch 配置）：
  平均 **86.4 s/epoch**、验证 5.4 s/epoch → 单次 150 epoch 约 **3.6 小时**。

---

## 3. 论文三模块与代码映射（已核对源码）

| 模块 | 代码位置 | 实际实现要点 |
|---|---|---|
| **DHF**（论文中亦称 CHF/Block History Fusion） | `DEIM-main/engine/backbone/PResNet_dense.py`：`Conv_Channel_HistoryFusion2` L736、`DenseMemoryBottleNeck` L1031、`DenseBlocks` L1198、`PResNet_dense` L1316；配置 `configs/deim_rtdetrv2/deim_r50vd_coordatt_exitfuse_stage4_MAL.yml` | `dense_stages: {4,5}` 对应 `backbone.res_layers.2`（6 blocks → 5 fusion）与 `.3`（3 blocks → 2 fusion），共 7 个融合模块；`dense_memory_ratio: 0.25` → memory 通道 C_m=64（Stage4）/128（Stage5）；`dense_fusion_mode: conv` = `Conv_Channel_HistoryFusion2`：候选 = 当前 block + 本 stage 所有之前 block 的 `mem`（无固定窗口、无 detach）沿通道拼接 → GAP → LayerNorm → Linear(C_max, max(16,C_max//8)) → ReLU → Linear(...,C_max) → Sigmoid → `fused = gate*feats + feats` → 1×1 Conv(C_max→C_m) → ReLU。是**同一 stage 内跨残差块/跨深度聚合，不是视频时序** |
| **DCCA** | `DEIM-main/engine/deim/HS_FPN.py`：`DctSpatialInteraction1` L310（外层包装 `DctSpatialInteraction_fft_SMSA` L362）；`engine/deim/hybrid_encoder.py` `HS3_HybridEncoder` L1182（`hfp_laterals`） | 逐通道 2D DCT（`torch_dct.dct_2d`，`norm='ortho'`，输入转 fp32）；掩码把左上角 `int(h*0.2) × int(w*0.2)` 置 0（默认 `ratio=(0.20,0.20)`，C3/C4 相同）；IDCT 回空间域后 `x ⊙ idct`；`select2` = 两层 3×3 Conv + LeakyReLU(0.1)；`channel_attn = SCSAPlug(dim=256, down_sample_mode="avg")`，其 `_channel_self_attention` = avgpool(7×7) → 1×1 pre → GroupNorm(1) → 1×1 Q/K/V → 空间 token 维 softmax → 1×1 proj → 最近邻上采样；`α = hf_gate_conv`、`β = hf_gate_attn` 为标量 `nn.Parameter`，初值均 0.5；`out = skip + α·out_high_conv + β·out_high_channel`；C3/C4 接 DCCA，C5 走单层 Transformer encoder（`use_encoder_idx: [2]`） |
| **MAL** | `DEIM-main/engine/deim/deim_criterion.py` `loss_labels_mal` L129-161 | `target_score = q = IoU` 后 `target_score.pow(self.gamma)`（L152）；`weight = pred_score.pow(gamma)*(1-target)+target`（L156，`mal_alpha=None` 时无 α）；`pred_score = sigmoid(logits).detach()`。配置 `DEIMCriterion.gamma: 2.0`；配置里的 `alpha: 0.75` 只对 VFL/focal 生效，对 MAL 不使用（matcher 另有自己的 `alpha: 0.25`）。同一个 γ 同时用于正样本目标和负样本权重 |

### 3.1 模型结构与冻结目标名（用于 `freeze:` 配置）

- 顶层模块：`backbone`、`encoder`、`decoder`。
- `backbone.res_layers.2` / `.3` 为 DenseBlocks（DHF 所在）；`encoder.hfp_laterals` 为两个 DCCA 实例；
  `decoder` 为 DFINE decoder。
- 已实现配置驱动冻结（`engine/misc/freeze_utils.py`，接入 `_solver.py` / `det_engine.py` /
  `yaml_config.py`），支持 `trainable_modules`、`frozen_modules`、`trainable_params`、
  `frozen_params`、`freeze_bn_stats`；冻结后自动跳过空优化器参数组，冻结模块内 BN 保持 eval；
  运行后写 `outputs/<run>/freeze_summary.json`。真实配置冒烟测试：
  `trainable_modules: ['decoder','encoder.hfp_laterals']` → 可训练 11,258,866 / 总 48,014,104（23.4%）。
  常用预设见 `PROJECT_STRUCTURE.md` 第 4 节；单元测试 `python3 DEIM-main/tests/test_freeze_utils.py`。
- 注意：冻结策略会改变训练动态，对照实验各组必须保持一致并在记录/论文中注明。

---

## 4. 已核实的关键审计发现（对应 `revision/REVISION_PLAN.md` A1–A5）

### 4.1 A1 测试集独立性 / 指标来源混用

- `DEIM-main/engine/solver/det_solver.py` L128-180：每个 epoch 用 `self.val_dataloader`
  评估，按 `coco_eval_bbox[0]` 保存 `best_stg1/best_stg2.pth`；配置中 val 路径为
  `VMamba/imagedata/newdata/val/...`。**代码路径没有用 test 选 checkpoint**；
  日志字段名 `test_coco_eval_bbox` 是历史命名误导，实际是 val 指标（`legacy_runs.csv` 已统一记为 `best_val_*`）。
- 但仓库里**确实存在 test 集评估产物**：`outputs/Channel_memory_fuse3_MAL/eval/predictions_fo.json`
  是 `generate_fo_predictions.py`（默认参数写死 `.../newdata/test` 和 `Channel_memory_fuse3_MAL/last.pth`，
  见 L138-144）生成的 test 预测。用 pycocotools `COCOeval` 复算得：
  **AP=0.6265，AP50=0.9367，AP75=0.7039，AR100=0.795**；阈值 0.73 下简单贪心匹配
  P≈0.960 / R≈0.874 / F1≈0.915（论文摘要 0.957/0.874/0.914，PR 图 AP50=0.937 正好对上）。
- 而消融表 0.573 / 0.604 / 0.605 / 0.606 与 val 日志量级吻合（例如
  `outputs/Channel_memory_fuse3_MAL` best val ep135: AP=0.5755, AP50=0.8846, AP75=0.6237；
  `Channel_memory_fuse3_MAL2` best val ep126: AP=0.5533, AP50=0.8784），
  但仓库所有 `outputs/*/log.txt` **无法精确复现表中四行**，且 DCCA-only 的输出目录
  `outputs/DCCA_RESnetAtt2` 不在仓库（`Dfinedecode_ResnetAtt_DCCA.yml` 的 `output_dir`）。
- 结论：不是简单的“文字误写”，而是**摘要/曲线用 test + last.pth，消融表接近 val 日志且原始记录不全**
  （指标来源混用）。返修必须：统一协议（val 选模型、test 仅最终一次性评估、不用 `last.pth` 的结果）；
  所有数字重新生成并记录到 `experiments/runs/<run_id>/result.json`。

### 4.2 A2 数据集来源与泄漏（已复现证据）

- 当前划分由 `scripts/split_coco.py` 对合并池做**图像级随机** 8:1:1；合并池中混入了
  `scripts/augment_coco.py` 生成的离线增强图（文件名 `_aug_0` / `_aug_1`），因此同源原图/增强图跨子集。
- `VMamba/imagedata/newdata/split_summary.json` 与 `annotations_for_training.json` 统计：
  - 图像：train/val/test = 1696 / 212 / 212（总 2120）
  - `annotations_for_training.json` 实例：2436 / 310 / 302（总 3048，与论文一致）；
  - `split_summary.json` 实例数为 2531/316/311=3158：差异来自 `prepare_annotations_for_training.py`
    过滤了占位 `category_id=0` 的标注（110 条）。
- 文件名前缀来源分布（train / val / test）：
  `fire` 964/121/133，`img` 351/47/36，`JPEGImages` 381/44/43。
- **md5 精确重复检查结果**：
  - train 内 30 张重复（1696→1666 unique），val 内 1 张重复，test 无内部重复；
  - **跨子集 17 组完全重复**（train↔val、train↔test）。例子：
    `fire_pic(188).jpg`(train) == `fire_pic(188)_aug_0.jpg`(val)；
    `fire_pic(214).jpg`(train) == `fire_pic(211).jpg`(test)；
    `fire_small(82)_aug_1.jpg`(train) == `fire_small(82).jpg`(val)；
    `fire_small(99)_aug_0.jpg`(train) == `fire_small(99).jpg`(test)；
    `fire_small(118)_aug_1.jpg`(train) == `fire_small(118).jpg`(test)。
- 返修必须重新划分：以去掉 `_aug_` 后缀的原图 ID（必要时按来源/场景/视频分组）为 group
  做 group-level 划分并去重；val/test 中禁止出现离线增强图；生成并冻结 `split_manifest`（含 hash/seed），
  重训并重报全部主实验结果。

### 4.3 A3/A4 指标定义、图 9 与误差统计

- COCO 评估日志 `test_coco_eval_bbox` 为 12 个标准量：
  `[AP, AP50, AP75, APs, APm, APl, AR@1, AR@10, AR@100, ARs, ARm, ARl]`。
  论文中的 “AR50” 不是该数组里的量（AP50>AR50 的矛盾正源于定义混乱）；
  小/中/大目标的 AP/AR 其实**已经在日志里**（索引 3-5 / 9-11），无需重训即可出尺寸分组表。
- F1：论文正文 0.914 @conf=0.73，图中 0.913 @conf=0.7387，属于阈值/四舍五入/匹配规则未统一；
  复算时必须固定阈值、匹配规则（贪心 vs 全局、IoU、重复框处理）并写进表注。
- 图 9 / EGR：`DEIM-main/tools/visualization/plot_history_selection.py` L218-219 定义
  `effective = 100 - 权重落在 (0.49, 0.51) 的百分比`。由于 sigmoid 输出集中在 0.5 附近，
  该比例约 75% 是定义带来的算术结果，**不能证明接近二值化的通道选择**；实际直方图集中在 0.4–0.6。
  应重写解释，改用方差/熵/阈值敏感性 + 随机初始化对照。
- 误检统计：`outputs/error_breakdown_error_summary.json` 记录
  TP=282, FP_background=40, FP_duplicate=18, FP_localization=11（总 FP 69 → 58.0%/26.1%/15.9%，对应论文 58%/26%/16%），
  由 `tools/analysis/detection_diagnostics.py` 生成；但该 JSON **没有记录分数阈值**，
  在 0.73 复算得到的是另一组计数（TP=264, FP=11），说明原统计用了更低阈值。返修需写清阈值/样本集/匹配规则并给出困难负样本示例。
- 参数量：日志 `n_parameters=48,014,103`，模型实际浮点参数 48,014,104（另有 1 个非浮点 parameter 不计）。
- 速度：论文 Speed 列带 `%` 但数值更像 FPS；需固定协议（硬件 RTX 5070、输入 512×512、batch、AMP/精度、
  warmup、是否含前后处理）重测；现有 `tools/benchmark/get_info.py` 默认输入 640×640，需显式改为 512。

### 4.4 A5 DHF 与 CoordAtt 混杂（已确认）

- `CoordAtt` 定义在 `PResNet_dense.py` L343；`BottleNeckwithCoordAtt` L371（`Block0BottleNeck` 继承它），
  `DenseMemoryBottleNeck` L1068 在 `cat([branch2b_out, fused_mem])` 后接 `CoordAtt(width+C_m)`；
  标准 stage 使用 `Blocks`（无 CoordAtt）。
- 同时 `branch2c` 输入通道由 `width` 变为 `width+C_m`（Stage4 256→320，Stage5 512→640）。
- 因此现有 DHF 消融把 DHF、CoordAtt、通道拼接加宽混在一起。必须补控制组：
  标准 ResNet-50、仅 CoordAtt、仅 DHF（去 CoordAtt）、CoordAtt+DHF 等，其它超参一致。

---

## 5. 现有工具与注意事项

- 实验流水线：
  - 新建版本化 YAML（`DEIM-main/configs/paper_v2/`）→ 写入 `experiments/queue.yaml`
    → `python3 pipeline/run_queue.py --queue experiments/queue.yaml --dry-run`
    → 去掉 `--dry-run` 执行。自动生成 `experiments/runs/<run_id>/{meta.json,config.resolved.yml,result.json}`，
    并更新 `experiments/registry.csv`；已完成 run 自动跳过。
  - 历史实验汇总：`python3 pipeline/summarize_legacy_runs.py` → `experiments/legacy_runs.csv`（17 个 run）。
  - 旧日志里的 `test_coco_eval_bbox` 一律当 **val** 指标；不要直接当作 test 结果引用。
- 现有评估脚本的坑：
  - `DEIM-main/tools/analysis/generate_fo_predictions.py` 与 `generate_coco_predictions.py`
    默认指向 `newdata/test` / 旧 checkpoint（`Channel_memory_fuse3_MAL/last.pth`）；`last.pth` 是最后一个 epoch，
    不是 best checkpoint。新建统一评估脚本时不要复用这些默认值。
  - `DEIM-main/tools/analysis/plot_pr_curves.py` 使用自写贪心 IoU 匹配（非 COCOeval 官方口径）；
    `tools/analysis/detection_diagnostics.py` 未把阈值写入输出 JSON。
  - `tools/benchmark/get_info.py` 默认 640×640；`tools/inference/torch_inf.py` 也写死 640×640 resize，而训练配置是 512×512。
- 运行时依赖（不入 git，本地保留）：`VMamba/`（含数据集 `VMamba/imagedata/newdata`）、`mamba_ssm/`、`.venv/`、`outputs/`。
  `DEIM-main/engine/deim/HS_FPN.py` 顶层 `from VMamba.classification.models.vmamba import SS2D`，
  `hybrid_encoder.py` 顶层 import `mamba_ssm`，因此单独运行 `DEIM-main/tests/test_freeze_utils.py` 时需要
  把仓库根目录和 `DEIM-main` 都加入 `sys.path`（测试文件已处理）。

---

## 6. 推荐下一步（与 `revision/REVISION_PLAN.md` 对齐）

1. **A1/A3**：写一个统一评估脚本，明确所有指标定义；对现有 checkpoint 统一在 val、test 上复算，
   记录每个数字的来源；确认论文所有数字/图与 checkpoint 的对应关系（目前已知混用 val/test 和 last.pth）。
2. **A2**：写干净划分脚本（去重 + 按原图分组，增强图仅 train 或改在线增强），输出来源统计与
   `split_manifest`；决定后用新划分重训所有主实验与消融（单次 150 epoch ≈ 3.6 h，必须串行/排队列）。
3. **A4/A5**：在 `EXPERIMENT_MATRIX.md` 中登记 8 组合消融 + CoordAtt 控制 + γ 敏感性；
   每次实验通过 `experiments/queue.yaml` 提交，冻结策略各组一致，结果自动进 `registry.csv`。
4. **B1–B8/C1–C6**：补方法细节、公式、图 1/6/7/9、引用、排版与回复信（详见 `revision/REVISION_PLAN.md`）。

---

## 7. 本文件维护约定

- 新的已核实事实、命令结果或踩坑记录，请追加到对应小节，并注明**日期 + 证据路径/命令**。
- 不要直接覆盖历史结论；若旧结论被推翻，保留原文并标注“（已过时，见 xxx）”。
- 绝不把 token、密码、私有凭据或大文件写入本文件。

---

## 8. 2026-12-17 夜间更新：clean_split_v2 / eval_unified / paper_v2 队列

- **用户已确认**：接受 `clean_split_v2` 划分；沿用 `pretrained: False`；主矩阵统一全参训练 + 显式
  `freeze:` 块记录（不额外冻结随机初始化模块），并强调后续补实验全部走 `experiments/queue.yaml` +
  `pipeline/run_queue.py`，配置显式 `freeze:` 并自动登记 registry。
- **clean_split_v2**（`scripts/build_clean_split.py`，输出 `VMamba/imagedata/clean_split_v2`）：
  旧 newdata 780 个原图组中 332 组跨子集、13 对 md5 精确重复、49 对 pHash64≤4 近重复；
  按 stem（去 `_aug_\d+` 与扩展名）分组 + md5 去重 + pHash≤4 合并（741 组）+ 按来源分层 8:1:1 seed42；
  train 593 组/1611 图像（593 原图 + 1018 增强）/2343 实例/84 负样本；
  val 74 原图/98 实例/15 负样本；test 74 原图/87 实例/11 负样本；
  完整性检查：跨子集同源组 0、跨子集 md5 重复 0、val/test 增强图 0。报告 `revision/data_audit.md`，
  清单 `revision/data_split_v2_manifest.json`。
- **统一评估** `tools/eval_unified.py`：
  - COCOeval 12 指标（AP/AP50/AP75/APs/APm/APl/AR1/AR10/AR100/ARs/ARm/ARl）；
  - 显式 `AR50` = COCOeval iouThrs=[0.5] maxDets=100 的 stats[8]（IoU=0.5 最大召回）；
  - 固定阈值 P/R/F1（per-image greedy matching，IoU≥0.5，阈值写入 JSON）；`best_f1` 网格搜索；
  - 默认 fp32（与训练期 val 评估一致）；test split 已有输出时默认拒绝覆盖（需 `--force`）。
  - 验证：旧 `Channel_memory_fuse3_MAL/best_stg2.pth` 在旧 val 复算 AP=0.57552/AP50=0.88461/AP75=0.62374，
    与 log epoch135 完全一致；旧 test 复算 AP=0.6257/AP50=0.9355/AR50=0.9901，
    P/R/F1@0.73=0.9527/0.8675/0.9081（`outputs/audit/legacy_MAL_best_stg2_{val,test}.json`）。
    结论：旧论文摘要/PR 图（AP50=0.937, P/R/F1@0.73≈0.957/0.874/0.914）确实来自 test+last.pth，
    旧消融表（0.573–0.606）与 val 日志量级相关但不能精确复现；新数字必须全部由 paper_v2 重训生成。
- **代码开关（向后兼容，默认值保持旧行为）**：
  - `DEIM-main/engine/deim/HS_FPN.py`：`DctSpatialInteraction_fft_SMSA(..., ratio=...)`；
  - `DEIM-main/engine/deim/hybrid_encoder.py`：`HS3_HybridEncoder(..., use_dcca=True, dcca_ratio=(0.20,0.20))`；
    `use_dcca=False` 时 hfp_laterals 替换为 `nn.Identity()`（保持其余结构/双线性插值不变）；
  - `DEIM-main/engine/backbone/PResNet_dense.py`：`PResNet_dense(..., coordatt_stages=(), dense_use_coordatt=True)`，
    `DenseBlocks(..., use_coordatt=True)`，`BottleNeckwithCoordAtt(..., use_coordatt=True)`，
    `DenseMemoryBottleNeck(..., use_coordatt=True)`。
- **paper_v2 配置**：`scripts/make_paper_v2_configs.py` 生成 23 份配置到
  `DEIM-main/configs/paper_v2/`（core 8 组合 seed0、2 个 CoordAtt 控制、6 个额外 seed、5 个 gamma、
  2 个 DCCA ratio）。均自包含：clean_split_v2 train/val、pretrained=False、显式统一 `freeze:` 块、
  `output_dir: outputs/paper_v2/<run_id>`。
  构建校验（模块数/参数量）：
  base 43.66M (coord=0,dct=0)、DHF-only 44.99M (coord=9)、DCCA-only 46.68M (dct=2)、
  full 48.01M (coord=9,dct=2，与原 48.014M 对齐)、CoordAtt-only 46.80M (coord=9,dct=2)、
  DHF-no-CoordAtt 47.85M (coord=0,dct=2)。代表性配置 GPU 前向+反向冒烟通过。
- **队列与冒烟**：`experiments/queue.yaml`（23 run，按 core→controls→seeds→gamma→ratio 排序），
  `experiments/queue_smoke.yaml`。冒烟 `smoke_v2_full_seed0_1ep`（1 epoch）已通过：
  exit 0，100.76 s/epoch，48,014,104/48,014,104 可训练，registry 自动写入，
  `experiments/runs/smoke_v2_full_seed0_1ep/{meta.json,config.resolved.yml,result.json,train.log}` 齐全。
  估算 150 epoch 单 run ≈ 4.2 h（单 5070 串行）。

---

## 9. 2026-12-18 00:16：磁盘空间保护

- 单 run 磁盘占用：周期性 `checkpoint*.pth`（8 个）+ `last.pth` + `best_stg1/stg2.pth` ≈ 8–10 GB；
  23 个 paper_v2 run 不做处理约 190–230 GB。当前磁盘总量 1007G，已用 156G，可用 ~801G（旧 outputs 约 85G，
  未改动）。虽未立即写满，但已加两层保护：
  1. `pipeline/disk_guard.py`（tmux 会话 `disk_guard`，每 60 s 扫描 `experiments/runs/*/result.json`）：
     对 status=done 的 `v2_*` run 自动删除 `checkpoint*.pth` 与 `last.pth`，保留
     `best_stg1.pth`/`best_stg2.pth`/`log.txt`/`freeze_summary.json`/`eval*`；只作用于
     `outputs/paper_v2/`，拒绝处理旧 `outputs/<legacy>`；日志 `outputs/disk_cleanup.log`；
     可用空间 <30GB 时写 `outputs/disk_low.flag` 并告警。
  2. `pipeline/run_queue.py`（供后续重新启动队列时使用）：启动每个 run 前检查可用空间
     （`PAPER_V2_MIN_FREE_GB`，默认 20GB），不足则中止；run 成功后自动 prune 中间 checkpoint
     （可用 `--no-prune` 关闭）。注意当前已在运行的队列进程是旧代码，由 `disk_guard` tmux 负责 prune。
- 预计保留量：每 run ~1.5 GB（2 个 best checkpoint）→ 23 run 约 35 GB；运行中峰值额外 ~8 GB。

---

## 10. 2026-12-22 08:40：主队列收尾与故障恢复

- 主队列 22/23 完成；最后 `v2_dcca_r03_seed0` 在 epoch 18 后卡死约 16 小时
  （主线程 98% CPU、GPU 5%/10.4GB，日志停在 epoch17，WSL2/GPU hang 迹象）；已 TERM 终止
  并记录 `status=failed`（`experiments/runs/v2_dcca_r03_seed0/result.json`）。
- 发现守卫脚本死锁：`run_pilot_after_main.sh` 的 `pgrep -f "pipeline/run_queue.py --queue experiments/queue.yaml"`
  匹配到了残留的 tmux 进程 cmdline，导致 AttnRes pilot 一直未启动。已修复两个守卫脚本的
  pgrep 正则（锚定 `^python3 -u ...$`），并重新启动：
  - tmux `attnres_pilot_queue`：正在训练 `v2_dhf_attnres_nocoordatt_seed0`（epoch 0 起，约 3.5h），
    之后自动 `v2_full_attnres_seed0`；
  - tmux `r03_retry_queue`：等待 pilot 队列结束后自动运行 `queue_r03_retry.yaml`
    （新增配置 `v2_dcca_r03_seed0_retry.yml`，新输出目录，原失败目录保留）。
- 3-seed / gamma / ratio 汇总见 `revision/results_summary.md` 与 `revision/EXPERIMENT_MATRIX.md` §12；
  仍无任何 test 评估。

---

## 11. 2026-12-25：关机后恢复检查 + P0 诊断 + AttnRes v2 pilot

- 机器重启后检查：确认队列 8 runs、统一 val/test 评估（34 行 `revision/paper_v2_results.csv`，33 done + 1 failed r03 由 retry 覆盖）均在关机前完成，无数据丢失；无训练进程。
- Phase C 产物：`revision/benchmark_speed_fp32.json` / `_fp16.json`（512×512, batch1, warmup50/timed200, Params/FLOPs/显存/FPS，含协议）；`tools/analysis/clean_test_report.py` + `revision/clean_test_report.md/json`（B6 FP 分解 + B7 GT 尺寸统计：74 图/87 实例，COCO 绝对面积 bucket large45/medium34/small8）。
- **协议核对发现**：`train.py` 的 argparse `--use-amp` 默认 False，而 `update_dict` 会把默认 False 覆盖 YAML 的 `use_amp: True`；因此之前所有 paper_v2 训练实际以 FP32 运行（统一一致，公平性不受影响）；后续文档/回复信应如实写 FP32 训练（benchmark 同时给了 FP32/FP16 推理）。若要改变需单独决定并全矩阵一致。
- **P0 AttnRes 诊断**（`tools/analysis/attnres_alpha_diagnostics.py`, `revision/attnres_alpha_diagnostics.md/json`）：对 `v2_dhf_attnres_nocoordatt_seed0/best_stg2.pth` 评估 8 个 val batch（每模块 65536 位置）：7 个融合模块的 depth-attention 归一化熵≈1.0000，mean max alpha≈1/T（完全均匀），query 范数仅 0.05–0.33 → 证实 AttnRes v1 退化为均匀历史平均（D1/D2/D6/D8）。
- 据此实现 **AttnRes v2** 最小修正（`attnres_v2`：凸组合 + 可学习 scalar gate，去掉 1×1 out_proj / 1/sqrt(C_m) 缩放，query/gate 使用 wd=0 参数组），新配置 `v2_dhf_attnresv2_nocoordatt_seed0.yml`（46,684,313 trainable；optimizer 4 groups；forward smoke OK），句柄 `experiments/queue_attnresv2.yaml` 已在 tmux `attnresv2_queue` 启动（约 3.5h），`disk_guard` 已恢复。
