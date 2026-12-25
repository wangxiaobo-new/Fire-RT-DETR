# 项目：基于改进 RT-DETR 的火焰检测（Measurement 大修返修 MEAS-D-26-21771）

## 当前任务

完成 Measurement 期刊大修（稿件 **MEAS-D-26-21771**，3 位审稿人共 31 条意见）。
核心目标不是润色语言，而是补齐实验证据、修正评估协议，使论文结论可被审稿人接受。

必读文件（按顺序）：

1. `论文待改/Comments for author of MEAS-D-26-21771.txt` —— 审稿意见英文原文
2. `论文待改/审稿意见翻译与论文不足分析.md` —— 中文翻译 + 不足分析 + A/B/C 返修优先级
3. `revision/REVISION_PLAN.md` —— 当前返修总表与进度（每次工作前后更新）
4. `revision/EXPERIMENT_MATRIX.md` —— 消融/控制/敏感性实验矩阵与队列计划
5. `PROJECT_STRUCTURE.md` —— 代码库、实验流水线、freeze 工具说明
6. `experiments/README.md` —— 实验注册与 queue 用法
7. `docs/AGENT_HANDOFF.md` —— 已核实的代码/数据/评估审计结论、远端与推送方式、交接注意事项

## 模块与代码位置

- **DHF**（Dense History Fusion，跨深度/跨残差块历史特征融合）：
  `DEIM-main/engine/backbone/PResNet_dense.py`
- **DCCA**（DCT 频域通道注意力，含 CoordAtt 等改动需拆分归因）：
  `DEIM-main/engine/deim/HS_FPN.py`、`DEIM-main/engine/deim/hybrid_encoder.py`
- **MAL**（Modified Adaptive Loss / VFL 正样本目标 `q^gamma`）：
  `DEIM-main/engine/deim/deim_criterion.py`
- 训练/配置：`DEIM-main/train.py`、`DEIM-main/configs/`
- 自动化实验流水线：`pipeline/run_queue.py`、`pipeline/config_utils.py`
- 数据划分与构建脚本：`scripts/`（`split_coco.py`、`validate_splits.py` 等）
- 数据本地路径：`VMamba/imagedata/newdata/{train,val,test}`（不入 git）

## 环境与算力

- 本地单卡 **NVIDIA RTX 5070 12GB**（WSL2），16 CPU，23GB RAM。
- 训练 Python：`python3`（conda 环境 `mambavision`，torch 2.8.0+cu128，CUDA 可用）。
  `.venv/bin/python` 当前无执行权限，不要使用。
- 单卡显存有限：**训练任务必须串行**，不要并行启动多个训练进程。
- 可用 `tmux` / `screen` 让长训练在后台持续运行。
- 训练入口：`python3 pipeline/run_queue.py --queue experiments/queue.yaml`（详见下）。

## 硬性约束（返修可信度，违反即返工）

1. **测试集独立**：测试集只能用于最终一次性评估；禁止用 test AP 选 checkpoint。
   模型选择必须依据验证集（val），并保留可审计的选择记录。
2. **指标口径**：历史 `outputs/*/log.txt` 中的 `test_coco_eval_bbox` 实际来自
   `val_dataloader`，只能当作 val 指标；不要把它写成 test 结果。
   统一 AP / AP50 / AP75 / AR / AR50 / Precision / Recall / F1@conf / FPS 的定义与
   数值来源（见 `revision/REVISION_PLAN.md` A3）。
3. **配置只增不改**：新实验配置一律放 `DEIM-main/configs/paper_v2/`，文件名带版本；
   旧配置不删除、不覆盖。
4. **实验可追溯**：所有新实验通过 `experiments/queue.yaml` + `pipeline/run_queue.py`
   提交并登记到 `experiments/registry.csv`；论文中每个数字必须能追溯到
   `experiments/runs/<run_id>/result.json` 或 `outputs/<run>/log.txt`。
5. **不编造实验/数字**：没有跑出的结果写 TODO，不得估算或伪造。
6. **公平对照**：对照组的 freeze 策略、预训练、输入分辨率、epoch 数、seed 必须一致
   并在记录中注明；不要修改旧输出目录（重新跑用新 output_dir）。
7. **默认用中文**与用户沟通（`language: zh`）；论文正文/回复信最终为英文，
   但中文工作稿与记录放 `revision/`。

## 实验流水线

```bash
# 1) 新建版本化配置（不要改旧 YAML）
#    DEIM-main/configs/paper_v2/<ver>_<name>_seed<N>.yml

# 2) 写入 experiments/queue.yaml（见 experiments/queue.example.yaml）

# 3) 预演
python3 pipeline/run_queue.py --queue experiments/queue.yaml --dry-run

# 4) 执行（可断点续跑，已完成 run 自动跳过；建议 tmux 内运行）
python3 pipeline/run_queue.py --queue experiments/queue.yaml

# 5) 查看结果
column -s, -t experiments/registry.csv | less -S
```

`freeze:` 配置可用于加速对照实验（见 `PROJECT_STRUCTURE.md` 第 4 节），
但必须保证对照组与实验组冻结策略一致。

## ARIS 科研技能（已安装）

项目级技能位于 `.claude/skills/`（symlink 到 `~/aris_repo/skills/`，由
`bash /home/wxb/aris_repo/tools/install_aris.sh` 安装）。常用技能：

- 实验：`/experiment-plan`、`/ablation-planner`、`/experiment-queue`、
  `/run-experiment`、`/monitor-experiment`、`/analyze-results`、
  `/result-to-claim`、`/experiment-audit`、`/dse-loop`
- 评审/改稿：`/auto-review-loop`、`/auto-review-loop-llm`、
  `/research-review`、`/kill-argument`
- 论文：`/paper-writing`、`/paper-plan`、`/paper-figure`、`/paper-write`、
  `/paper-compile`、`/auto-paper-improvement-loop`、`/paper-claim-audit`、
  `/citation-audit`、`/integrity-forensics`
- 返修回复：`/rebuttal`、`/resubmit-pipeline`
- 跨会话记忆：`/research-wiki init`

审稿后端配置：`.aris/reviewer.json` 选择 `claude-code`（本地 Claude Code CLI，
经 `.mcp.json` 的 `claude-review` MCP 桥接；当前 CLI provider 为 DeepSeek）。
若后续安装 Codex MCP 或配置其他 API，可在 `.aris/reviewer.json` 切换 backend。

安装说明：修改技能后需重启 Claude Code 会话才会刷新 skill 列表。

## 远端评审反馈（GitHub，主要 AI 审阅渠道）

- 审阅仓库：`https://github.com/wangxiaobo-new/Fire-RT-DETR`，分支 `experiment/validation-audit`
  （本地便携镜像 `/home/wxb/Fire-RT-DETR`；研究主工作区仍是 `/home/wxb/mamba-main`）。
- 另一个 AI 的改进措施/意见可能出现在任意 `experiment/*` 分支（如
  `experiment/ai2-recall`、`experiment/ai2-dhf-controls`、`experiment/ai2-dcca-region`，
  文件如 `AI2_RECALL.md`、`AI2_HANDOFF.txt`、`AI2_DCCA_HANDOFF.md`、`review/*`），
  自动镜像在 `revision/github_review/<branch-slug>/`；请以最新 AI2 handoff 为准
  （当前 `AI2_RECALL.md`：不启动新训练、不中断进行中的作业、先解决漏报/误报与评估统计问题）。
- **每次开始任何新实验前必须运行**（`pipeline/run_queue.py` 启动时也会自动调用）：
  ```bash
  bash pipeline/pre_experiment_pull.sh
  ```
  查看是否有新 review commit / 新意见；有则先据此调整实验设计/配置/优先级，再开新实验。
- 工作完成后提交到本地 `main`：old workspace 的 post-commit hook 会自动把已提交内容同步到
  `/home/wxb/Fire-RT-DETR` 并推送 GitHub；另有 tmux `github_autopush` 每 2 分钟兜底。
- GitHub 推送认证：repo-local credential helper 读取 `/root/.github_token`（或环境变量
  `GH_TOKEN`/`GITHUB_TOKEN`）；token 需有该仓库写权限。
- 本地 ARIS reviewer（`/auto-review-loop` 等）作为辅助；GitHub 上另一个 AI 的审阅意见优先。

## 返修工作区约定

- `revision/REVISION_PLAN.md`：所有审稿意见 → 动作 → 状态 → 证据链接的总表；
  每次完成一项就更新状态并记录证据路径。
- `revision/EXPERIMENT_MATRIX.md`：待跑实验矩阵（消融、控制、seed、指标）。
- `revision/FAILURE_DIAGNOSIS.md`：**模块无效/负收益/落在噪声内时的自主诊断协议**
  （先排除测量协议噪声 → 机制假设 → 文献/源码核验 → 可证伪 pilot → 决定论文口径）。
  触发时调用 `/research-lit`、`/novelty-check`、`/web-debug-search`、`/arxiv`、
  `/semantic-scholar`、`/openalex`、`/research-review`、`/experiment-audit`、
  `/result-to-claim` 等技能，报告写 `revision/FAILURE_DIAGNOSIS_REPORT.md`，
  新 pilot 追加到 `EXPERIMENT_MATRIX.md`；**单卡串行，不要并行启动训练**；
  不得编造结论或把负结果写成正结果。
- 运行自动评审/论文技能产生的工件（`review-stage/`、`refine-logs/`、
  `EXPERIMENT_LOG.md` 等）默认放在项目根或技能约定位置，保持可追溯。
- 版本管理：小步提交，一次逻辑改动一个 commit；不要提交权重、数据集、
  大日志、`.claude/`、`.aris/` 本地状态。

## 当前进度（2026-12-17 初始化）

- [x] 建立实验流水线 / registry / freeze 工具（commit `c4b21cb`）
- [x] 审稿意见翻译与不足分析（`论文待改/审稿意见翻译与论文不足分析.md`）
- [x] 安装 ARIS Claude Code 科研技能并配置项目上下文
- [ ] A 级阻断项：测试集泄漏核查、数据去重与分组划分、指标口径统一、消融矩阵
- [ ] B 级：方法细节补全、gamma 敏感性、FPS 协议、火焰专用方法对比、尺寸分组分析
- [ ] C 级：图表/公式/引用/排版修订
- [ ] 返修回复信（response letter）与修订稿定稿

## Pipeline Status

```yaml
stage: review
idea: "基于改进 RT-DETR 的火焰检测（DHF+DCCA+MAL）Measurement 大修返修"
contract: "revision/REVISION_PLAN.md"
current_branch: "main"
baseline: "paper baseline mAP 57.3 (旧口径，待按新协议复现)"
training_status: idle
language: zh
active_tasks:
  - "A1 测试集独立性与 checkpoint 选择核查"
  - "A2 数据集去重/来源统计/分组划分"
  - "A3 指标口径统一与复算"
  - "A4 消融矩阵（8 组合 + CoordAtt 控制 + 多 seed）"
next: "先读 revision/REVISION_PLAN.md，执行 A1/A2/A3 审计，再生成 paper_v2 配置与 queue"
last_updated: "2026-12-17 23:00"
```
<!-- ARIS:BEGIN -->
## ARIS Skill Scope
ARIS skills installed in this project: 58 entries.
Manifest: `.aris/installed-skills.txt` (lists every skill ARIS installed and its upstream target).
For ARIS workflows, prefer the project-local skills under `.claude/skills/` over global skills.
Do not modify or delete files inside any skill that is a symlink (symlinks point into `/home/wxb/aris_repo`).
Update with: `bash /home/wxb/aris_repo/tools/install_aris.sh`  (re-runnable; reconciles new/removed skills).
<!-- ARIS:END -->