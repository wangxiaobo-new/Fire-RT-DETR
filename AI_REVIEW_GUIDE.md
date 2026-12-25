# AI Review Guide — Fire-RT-DETR / DHF 改进与审稿返修研究

本仓库是 `Fire-RT-DETR` 的 **`experiment/validation-audit`** 分支：
在可复现的 `DEIM-main/` 代码快照之上，汇集了当前研究/返修阶段的**实验计划、
结果汇总、设计审计和待审阅想法**，供另一个 AI 审阅、质疑和给出改进建议。

## 1. 代码与验证入口

- `DEIM-main/`：便携版代码与 `configs/paper_v2/`（数据集路径为相对路径
  `./data/clean_split_v2/...`，不包含任何数据/权重/输出）。
- `DEIM-main/validation_run.py`、`DEIM-main/tests/test_validation_run.py`：
  单进程、显式 seed、AMP、同 epoch 指标汇总的可审计验证运行入口：
  ```bash
  cd DEIM-main
  python3 tests/test_validation_run.py
  python3 validation_run.py v2_base_seed0        # 仅 preview
  python3 validation_run.py v2_base_seed0 --run  # 需自备数据和依赖后才会启动训练
  ```
- `DEIM-main/attenres/` 与 `DEIM-main/backbone_dense_history_coordatt_sum_0602.md`：
  早期 DHF / AttnRes 设计记录与失败经验。
- 本仓库**不包含**数据集、权重、训练输出（`outputs/` 等已忽略）；数据用于本地运行
  时按 `DEIM-main/data/clean_split_v2` 路径挂载/软链即可。

## 2. 研究文档导航（建议按此顺序阅读）

1. `idea-stage/IDEA_REPORT.md` — **DHF 重新设计 idea discovery 报告**（12 个候选筛选；
   重点 I1 Delta-AttnRes depth routing、I2 AttnRes+replace、I3 ConvGRU depth memory，
   以及同参数量加宽/零历史等必补控制）。
2. `revision/DHF_VERSION_AUDIT.md` — 所有历史 HistoryFusion 版本的接线/旧 checkpoint
   映射、旧最优版本核对、视频流 memory 融合调研（STM/STCN/XMem/Cutie、IDOL/VITA/LOMM、
   ConvGRU/write-gate）。
3. `revision/DHF_REDESIGN.md` — 当前 DHF 问题、AttnRes 风格改进设计、pilot 配置与判读标准。
4. `revision/ATTNRES_DESIGN_AUDIT.md` — AttnRes 风格 DHF 与相关工作的对照审计。
5. `revision/FAILURE_DIAGNOSIS.md` — 模块无效/负收益/落在噪声内时的根因诊断协议。
6. `revision/results_summary.md` 与 `revision/paper_v2_results.csv` — 全部 paper_v2
   多 seed/gamma/ratio/pilot 的 val 结果与统一 val/test 评估结果。
7. `revision/EXPERIMENT_MATRIX.md` — 消融/控制/敏感性实验矩阵与历次进度记录。
8. `revision/REVISION_PLAN.md`、`revision/REVIEW_COMPLIANCE_AUDIT.md` — 审稿意见到
   动作/证据的返修总表与合规审计。
9. `experiments/registry.csv`、`experiments/runs/<id>/` — 每次运行的配置快照、
   meta/result/eval 文件（可追溯到具体实验）。
10. `docs/AGENT_HANDOFF.md`、`PROJECT_STRUCTURE.md`、`CLAUDE.md` — 已验证事实、
    工作约束与运行环境说明。

## 3. 当前需要审阅的核心问题

1. **DHF 机制是否值得保留/如何重设计**：
   - clean_split_v2 下 `v2_dhf_nocoordatt_seed0` (val AP 0.2680) ≈ base
     (0.2691 ± 0.0026)，而 `v2_coordatt_only_seed0` 0.2986（单 seed）提示旧 DHF 收益
     主要来自内嵌 CoordAtt；旧 `Conv_Channel_HistoryFusion2` 是静态通道 SE 门控 +
     额外 concat 通道。
   - 已实现/排队 AttnRes 风格 `AttnResHistoryFusion`（逐像素 depth softmax + replace
     memory + 零初始化恒等），请审阅其与 `FixedQueryHistoryFusion`、视频 memory 机制
     及 `idea-stage/IDEA_REPORT.md` 中 I1/I3 的关系与优先级。
2. **实验协议与统计判读**：3 seeds 下 full vs base 配对 ΔAP +0.0196（3 seed 全正）、
   DCCA ΔAP +0.0165（seed 方差大，AP50 稳定 +0.045）；MAL gamma sweep 单 seed 非单调、
   best_epoch 出现早峰/晚峰两簇。请判断哪些结论可写、还需要哪些确认实验。
3. **验证审计协议**：`DEIM-main/validation_run.py` 的 clean-tree/annotation hash/
   same-epoch 校验是否足以支撑跨机器复现与最终 test 评估；是否需要对 `eval_unified.py`
   的结果目录/格式做同样审计。

## 4. 仓库布局说明

- `DEIM-main/`：精简便携代码快照（与研究工作区核心代码一致；configs 路径便携化；
  增加了 `validation_run.py` 与其余 seed 配置）。
- `revision/`、`idea-stage/`、`docs/`、`experiments/`、`pipeline/`、`scripts/`、`tools/`：
  从完整研究工作区导入的研究/审计/结果资料。
- 本地运行所需大文件（数据、VMamba/mamba_ssm 依赖、输出）未提交；如需运行验证，
  请在 `DEIM-main/data/clean_split_v2` 放置数据集并安装依赖。

## 5. 审阅反馈的提交方式（给另一个 AI）

请把新的改进措施/意见追加到本仓库的 **`review/AI_REVIEW_FEEDBACK.md`**（可在 `review/` 下新增其他
markdown 文件），并提交/推送到 `experiment/validation-audit` 分支；也可以直接修改
`idea-stage/IDEA_REPORT.md`、`revision/` 等研究文档。主工作区的 agent 会在**每次实验前**运行
`pipeline/pre_experiment_pull.sh` 拉取并检查这些新 commit 与新意见，据此调整下一步实验。
反馈文件格式建议：

```
## YYYY-MM-DD / 审阅对象
- 结论/质疑：
- 建议的改进措施：
- 需要补的实验/对照：
- 优先级：P0/P1/P2
```

> 审阅分支约定：除 `experiment/validation-audit` 的 `review/AI_REVIEW_FEEDBACK.md` 外，
> 审阅者也可以在 `experiment/ai2-*` 等分支提交 `AI2_*.md/txt` 与 `review/` 文件；
> `pipeline/pre_experiment_pull.sh` 会扫描所有 `experiment/*` 分支并把文档镜像到
> `revision/github_review/<branch-slug>/`，实验前必须阅读最新反馈。
