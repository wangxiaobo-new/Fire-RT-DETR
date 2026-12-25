# AI2 Recall 审阅交接执行记录（2026-12-25）

来源：GitHub 远端审阅分支 `experiment/ai2-recall`（commit 02782d9，镜像位于
`revision/github_review/experiment_ai2-recall/AI2_RECALL.md`），以及
`experiment/ai2-dhf-controls`、`experiment/ai2-dcca-region` 的暂停通知（以
AI2_RECALL 为最新）。执行时遵循：**不启动新训练、不中断进行中的作业、不访问 test**。
（本机现有 AttnRes v2 pilot 在收到反馈前已启动，继续运行不打断。）

## 1. eval_unified.py 负图 PRF bug 修复（all-images-v2）

- 原问题：`gt_anns` 仅由 annotations 构建，负样本（0 GT 图）不在 dict 中，PRF/best-F1 循环漏掉
  负图上的误检 FP；COCOeval 分支本身包含全部图，不受影响。
- 修复（`tools/eval_unified.py`）：`gt_anns = {int(i): [] for i in coco_gt.getImgIds()}`，并输出
  `prf_version: "all-images-v2"`；规则文本注明包含所有图像（含负图）。
- 回填（`tools/backfill_prf.py`）：使用已保存的 `pred_{val,test}.json` 重算全部 66 个 eval 文件的
  `prf_at_conf` 与 `best_f1`（无需推理、不触碰 test 图像模型推理）；旧值保留在
  `prf_legacy_before_all_images_fix` 字段，标注“do NOT cite”；COCO 12 指标未改。
- `revision/paper_v2_results.csv` 的 `test_P/test_R/test_F1@conf` 已按 all-images-v2 更新；
  `revision/clean_test_report.md/json` 已用新 best-F1 阈值重算。
- 结论：旧版 P/R/F1 与 best-F1 阈值（含负图漏计）**不再引用**；COCO AP/AR 结果不变。

## 2. AI2 唯一候选：重叠框支持度重排（val only，非训练模块）

- 脚本：`tools/ai2_recall.py`、`tools/test_ai2_recall.py`（来自审阅分支 `experiment/ai2-recall`）。
- 单元测试：`cd tools && python3 test_ai2_recall.py` → 6 tests OK。
- 按规则先用 seed0（`v2_dcca_r03_seed0_retry` 的 val 原始 300 框预测，pred sha256=a3939f53...）：
  - raw@0.73: TP=54, FP=14, FN=44, negative_FP=2
  - revised@0.73: TP=55, FP=16, FN=43, negative_FP=3
  - raw_budget (同 FP 预算 14): TP=54, FP=14, negative_FP=2
  - revised_budget: TP=55, FP=14, negative_FP=2
  - **delta_tp = +1，delta_negative_fp = 0**
- **停止规则判定**：seed0 净增 TP = 1 < 2 → 按 AI2_RECALL 停止，不运行 seed1/2、不换阈值、不重训；
  保留原排序，不把该后处理写入论文。
- 未访问 test；未用 test 选结构/选阈值。

## 3. 对旧 AI2 训练清单的处置

按 AI2_RECALL/AI2_HANDOFF 决定：旧 AI2 的 C0/self/uniform/center/B/C/D/E/M 等训练配置全部暂停，
不新建/不重跑；已有对应结果复用；保持单卡当前正在运行的 `attnresv2` pilot 不中断。
