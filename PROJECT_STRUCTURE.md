# 论文项目结构与实验工作流

本仓库是一个**统一 git 仓库**（工作区根目录 `/home/wxb/mamba-main`），用于版本化管理
“基于改进 RT-DETR 的火焰检测”论文相关代码、配置、脚本、实验注册表和论文文档。
大体积权重、数据集、训练输出已由 `.gitignore` 忽略。

## 1. 目录结构

```text
/home/wxb/mamba-main/
├── DEIM-main/                     # 论文主代码（检测框架）
│   ├── engine/                    # backbone / encoder / decoder / criterion / solver
│   │   ├── backbone/PResNet_dense.py        # DHF（DenseBlocks + Conv_Channel_HistoryFusion2 + CoordAtt）
│   │   ├── deim/HS_FPN.py                   # DCCA（DctSpatialInteraction1 + SCSAPlug）
│   │   ├── deim/hybrid_encoder.py           # HS3_HybridEncoder（C3/C4 接入 DCCA）
│   │   ├── deim/deim_criterion.py           # MAL（loss_labels_mal）
│   │   ├── misc/freeze_utils.py             # [新增] 配置驱动 freeze 工具
│   │   └── solver/                          # 训练循环 / checkpoint 选择
│   ├── configs/                   # 历史配置 + 新实验配置（建议新配置放 configs/paper_v2/）
│   ├── tools/                     # 分析、可视化、benchmark、实验脚本
│   ├── attenres/、backups/        # 历史设计记录（保留可回溯）
│   └── train.py
├── scripts/                       # 数据集构建 / 合并 / 划分 / YOLO 对比等脚本
├── tools/                         # 根级分析与诊断脚本（detection_diagnostics 等）
├── pipeline/                      # [新增] 自动化实验流水线
│   ├── run_queue.py               # 队列 runner（快照 + registry + 断点续跑）
│   ├── summarize_legacy_runs.py   # 导入历史 outputs 日志
│   └── config_utils.py
├── experiments/                   # [新增] 实验注册与快照
│   ├── README.md
│   ├── registry.csv               # 新实验索引
│   ├── legacy_runs.csv            # 历史实验汇总（val 指标）
│   ├── queue.example.yaml
│   └── runs/<run_id>/             # 每次运行：meta.json / config.resolved.yml / result.json
├── 论文待改/                      # 审稿意见翻译与分析等文档（PDF 已忽略）
├── revision/                      # [新增] Measurement 大修返修工作区
│   ├── REVISION_PLAN.md           # 审稿意见 → 动作 → 状态 → 证据 总表
│   ├── EXPERIMENT_MATRIX.md       # 消融 / 控制 / 敏感性 / 多种子实验矩阵
│   └── README.md
├── CLAUDE.md                      # [新增] 项目级 Claude Code / ARIS 上下文与硬性约束
├── .mcp.json                      # [新增] ARIS claude-review MCP 桥接配置
├── 论文转pdf.docx                  # 论文中文稿
├── PROJECT_STRUCTURE.md           # 本文件
└── .archive/                      # 本地归档（已忽略）：原 DEIM-main 上游 .git 备份
```

> 运行时依赖（体积大，不纳入本仓库，保留在本地磁盘）：`VMamba/`（含数据集
> `VMamba/imagedata/newdata`）、`mamba_ssm/`、`.venv/`、`outputs/`、`datasets/`。

## 2. 版本控制规范

### 已建立的基线

- `baseline-20261217`：整理前的完整工作区快照（d49889f），包含此前 341 个未提交改动对应的最终状态。
- 原 `DEIM-main/.git`（仅上游 DEIM 历史、无个人提交）已移至 `.archive/DEIM-main.upstream.git` 保留。

### 规则

1. **配置只增不改**：任何超参数/结构实验都新建 YAML，文件名带版本或 run_id；旧配置不删除、不覆盖。
2. **一次逻辑改动一次 commit**：先 `git add` 相关文件并写清楚 commit message；运行长训练前保证工作区干净（或至少记录 `git_dirty` 标记，pipeline 会自动记录）。
3. **大文件不入库**：`.pth/.pt/.onnx/.so/.pdf/zip`、`outputs/`、`VMamba/`、`datasets/` 等已在 `.gitignore` 忽略；实验可追溯性靠 `experiments/registry.csv` + `runs/<run_id>/` 中的配置/指标快照。
4. **历史输出保留在磁盘**：`outputs/*/log.txt` 不被删除，汇总到 `experiments/legacy_runs.csv`。
5. **不要删除旧实验目录**：如需清理磁盘，只删 `.pth` 权重，保留 `log.txt` 与 `eval/` 下小文件。

### 常用回溯命令

```bash
git log --oneline --graph --decorate      # 查看提交历史
git show <commit>:DEIM-main/.../x.py      # 查看某文件历史内容
git diff <old_commit> -- <path>           # 对比两版差异
git tag -l                                # 查看快照标签
```

### 远端仓库

远端为 Forgejo 服务 `https://git.at.lineskys.com:2678/Wangxiaobo`（暂未配置凭据/具体仓库地址）。
拿到具体仓库 URL 后执行：

```bash
git remote add origin <repo_url>
git push -u origin main
```

## 3. 自动化实验流水线

详见 `experiments/README.md`。基本流程：

1. 在 `DEIM-main/configs/paper_v2/` 新建版本化配置（可按模块/seed/freeze 命名）；
2. 在 `experiments/queue.yaml` 登记 run（`id`、`config`、`output_dir`、可选 `overrides`/`seed`）；
3. `python pipeline/run_queue.py --queue experiments/queue.yaml --dry-run` 检查命令；
4. `python pipeline/run_queue.py --queue experiments/queue.yaml` 执行（已完成的 run 自动跳过，可反复续跑）；
5. 结果自动写入 `experiments/runs/<run_id>/` 和 `experiments/registry.csv`。

说明：
- 训练日志中的 `test_coco_eval_bbox` 实际来自 `val_dataloader`（代码按验证集选 best checkpoint）；registry 中用 `best_val_*` 命名以避免误解。
- 后续统一的独立测试集评估脚本将单独补充（test 只做最终一次性评估）。

## 4. 训练冻结（加速实验）

`DEIM-main/engine/misc/freeze_utils.py` 已实现配置驱动的冻结，并在 solver / 训练循环中自动生效：

- 训练配置 YAML 顶层加 `freeze:` 块；
- 冻结参数 `requires_grad=False`（反向图在冻结边界截断，只训练相关模块，显著加快训练）；
- 优化器只接收 `requires_grad=True` 的参数（已修改 `yaml_config.get_optim_params` 跳过空参数组）；
- 完全冻结子模块中的 BatchNorm 自动保持 `eval` 模式（不更新 running stats）；
- 运行后 `outputs/<run>/freeze_summary.json` 记录可训练/冻结参数量与匹配情况。

配置字段：

| 字段 | 含义 |
|---|---|
| `trainable_modules` | 只训练这些模块路径下的参数（点分前缀，如 `decoder`、`encoder.hfp_laterals`、`backbone.res_layers.2`） |
| `trainable_params` | 只训练完整参数名匹配任一正则的参数 |
| `frozen_modules` | 强制冻结的模块路径前缀（优先级最高） |
| `frozen_params` | 强制冻结的参数名正则 |
| `freeze_bn_stats` | 默认 `true`；冻结模块中的 BN 保持 eval，不更新统计量 |

示例（只训练检测头与 DCCA，冻结 backbone 其余部分）：

```yaml
freeze:
  trainable_modules:
    - 'decoder'
    - 'encoder.hfp_laterals'
  freeze_bn_stats: true
```

论文各模块的常用冻结示例（按实际模型模块名）：

```yaml
# 只训练 DCCA 频域分支（C3/C4 两个 hfp_laterals 实例）
freeze:
  trainable_modules: ['encoder.hfp_laterals']

# 只训练 DHF（dense_stages={4,5} 对应 backbone.res_layers.2 / .3）
freeze:
  trainable_modules: ['backbone.res_layers.2', 'backbone.res_layers.3']

# 冻结骨干、训练 encoder + decoder（常用加速基线；MAL/VFL 对比时两组保持一致）
freeze:
  frozen_modules: ['backbone']

# 只训练 decoder（MAL/VFL 仅改损失时的快速、公平对照）
freeze:
  trainable_modules: ['decoder']
```

注意：冻结会改变训练动态，实验比较时务必保证对照组与实验组的冻结策略一致，并在论文/记录中注明。

## 5. ARIS 科研技能与返修工作区

已安装 [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) 的
Claude Code 技能（项目级 symlink，位于 `.claude/skills/`，不入 git）：

- ARIS 仓库：`/home/wxb/aris_repo`（更新：`cd /home/wxb/aris_repo && git pull`；
  新增/删除技能后重跑 `bash /home/wxb/aris_repo/tools/install_aris.sh /home/wxb/mamba-main`）
- 安装清单：`.aris/installed-skills.txt`（本地状态，已忽略）
- 审稿后端：`.aris/reviewer.json` → `claude-code`（经 `.mcp.json` 的
  `claude-review` MCP 桥接本地 Claude CLI；路径解析见 `tools/claude_cli_wrapper.sh`）
- 技能更改后需重启 Claude Code 会话生效

常用技能：

- 实验规划/执行：`/experiment-plan`、`/ablation-planner`、`/experiment-queue`、
  `/run-experiment`、`/monitor-experiment`、`/analyze-results`、`/result-to-claim`
- 审计/评审：`/experiment-audit`、`/research-review`、`/auto-review-loop`、`/kill-argument`
- 论文/返修：`/paper-writing`、`/paper-claim-audit`、`/citation-audit`、
  `/auto-paper-improvement-loop`、`/integrity-forensics`、`/rebuttal`

返修追踪：`revision/REVISION_PLAN.md`（总表）与 `revision/EXPERIMENT_MATRIX.md`
（待补实验矩阵）。每次工作前后更新状态并写清证据路径。

## 6. 当前待办（后续迭代）

1. 远端 git push（需具体仓库地址与凭据/token）。
2. Phase 0/1：干净数据划分（去重、按原图分组）、统一评估脚本（val/test 分离、指标定义统一）。
3. 按审稿意见补实验矩阵，全部通过 `pipeline/run_queue.py` 提交并由 registry 追踪。
4. 按 `revision/REVISION_PLAN.md` 推进 A 级阻断项；通过 ARIS 技能进行
   claim 审计、自动评审循环和返修回复信起草。
