# 返修工作区（Measurement 大修 MEAS-D-26-21771）

本目录用于追踪返修改进：审稿意见 → 动作 → 证据 → 状态。

- `REVISION_PLAN.md`：总表（按 A/B/C 优先级），每次完成一项更新状态与证据链接。
- `EXPERIMENT_MATRIX.md`：待补实验矩阵（消融 / 控制 / 敏感性 / 多种子 / 指标）。
- 审稿意见原文与中文分析见 `../论文待改/`。

## 每次会话建议流程

1. 读 `REVISION_PLAN.md` 顶部"下一步"，确认本轮目标。
2. 涉及新实验：先在 `EXPERIMENT_MATRIX.md` 登记 run_id / 配置路径，
   新建 `DEIM-main/configs/paper_v2/` 配置，写入 `experiments/queue.yaml`，
   `--dry-run` 确认后执行（单卡串行，建议 tmux）。
3. 跑完更新 `experiments/registry.csv`（pipeline 自动）与 `REVISION_PLAN.md` 状态。
4. 修改论文文本时，每个数字附来源（`experiments/runs/<id>/result.json`
   或 `outputs/<run>/log.txt`）；不得引用无法追溯的数字。
5. 提交 git 时小步 commit，说明对应审稿意见编号（如 `R1-4`, `R2-5`）。

## 相关 ARIS 技能

- 审计/规划：`/experiment-plan`、`/ablation-planner`、`/experiment-audit`、`/result-to-claim`
- 执行/监控：`/run-experiment`、`/experiment-queue`、`/monitor-experiment`、`/analyze-results`
- 论文修订：`/auto-review-loop`、`/paper-claim-audit`、`/citation-audit`、
  `/auto-paper-improvement-loop`、`/rebuttal`
