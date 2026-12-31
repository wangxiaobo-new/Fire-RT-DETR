# 返修总表（MEAS-D-26-21771）

> 来源：`论文待改/Comments for author of MEAS-D-26-21771.txt` 与
> `论文待改/审稿意见翻译与论文不足分析.md`。
> 状态：`TODO` / `DOING` / `DONE` / `BLOCKED`。证据一律写相对路径。

## 第一优先级（A 级：可信度阻断项）

| ID | 审稿意见 | 动作 | 状态 | 证据/备注 |
|---|---|---|---|---|
| A1 | R1-2, R2-4 测试集参与选模型 | 核查 `DEIM-main/engine/solver/` 与训练日志，确认 checkpoint 选择实际依据；改为 val 选模型，test 仅最终一次性评估；记录选择过程 | DONE | 代码路径 `det_solver.py` L128-180 按 `val_dataloader` 选 `best_stg1/stg2`，`test_coco_eval_bbox` 仅为历史命名；但旧产物混用 val/test（`predictions_fo.json` 来自 test+last.pth）。证据：`docs/AGENT_HANDOFF.md` §4.1、`outputs/audit/legacy_MAL_best_stg2_{val,test}.json`；新流程通过 `tools/eval_unified.py` 强制 val/test 分离（test 一次性） |
| A2 | R1-3, R2-7 数据集来源/去重/划分不透明 | 统计各来源图像数/实例数/场景分布；按图像哈希/感知哈希去重；按视频/场景/来源分组后 8:1:1 划分；输出各子集统计与重叠检查（`scripts/`） | DONE | 旧划分审计：780 原图组中 332 组跨子集、13 对 md5 重复、49 对 pHash≤4 近重复。新划分 `VMamba/imagedata/clean_split_v2`（741 组；train 593组/1611张含1018增强，val 74原图，test 74原图；跨子集重叠=0，val/test 增强=0）。脚本 `scripts/build_clean_split.py`，报告 `revision/data_audit.md`，清单 `revision/data_split_v2_manifest.json`；用户已确认接受该划分 |
| A3 | R1-10, R2-5, R3-6 指标定义/数值冲突 | 统一指标脚本与定义；复算 AP/AP50/AP75/AR/AR50/P/R/F1@conf；核对摘要 0.937、表格 0.903、F1 0.913/0.914、Recall 0.692 vs AR；Speed(%)→FPS 并给出测量协议 | DOING | `tools/eval_runs.py` 已于 2026-12-22 22:17 启动对 25 个 done v2 run 做统一 val/test 评估（日志 `outputs/eval_runs.log`，已产出 9+ 个 eval_test.json，进行中）；FPS 协议仍未做 | `tools/eval_unified.py` 完成：COCO 12 指标 + 显式 `AR50`(IoU=0.5,maxDets=100) + 固定阈值贪心匹配 P/R/F1 + 元数据/hash。已在旧 val 集复算 `Channel_memory_fuse3_MAL/best_stg2.pth` 与日志一致（AP 0.57552/AP50 0.88461/AP75 0.62374）。旧 test 复算 AP=0.6257/AP50=0.9355，P/R/F1@0.73=0.953/0.868/0.908（与论文 0.937/0.957/0.874/0.914 不一致，证明旧产物混用 checkpoint 与集合）。新数字待 paper_v2 重训后统一生成；FPS 协议待补 |
| A4 | R1-4, R3-7 消融归因不足 | 补 8 组合消融（base / DHF / DCCA / MAL / DCCA+DHF / DHF+MAL / DCCA+MAL / full），每个组合报 mAP/AP50/AP75/P/R/AR/参数量/FLOPs/显存/FPS；关键配置 ≥3 seeds | DOING | 8 组合+控制+gamma/ratio 全部跑完（25 done runs，含 base/DCCA/full 3 seeds、AttnRes 2 pilot、r03 retry）；见 `revision/results_summary.md`、`revision/REVIEW_COMPLIANCE_AUDIT.md`。仍缺：单 seed 行多 seed、FLOPs/显存/FPS/P/R/F1 正式表；结论与原稿相反需改写 | `DEIM-main/configs/paper_v2/` 已生成 23 份配置（脚本 `scripts/make_paper_v2_configs.py`），`experiments/queue.yaml` 已登记 23 个 run；已加模块开关（HS3 `use_dcca/dcca_ratio`；PResNet_dense `coordatt_stages/dense_use_coordatt`）并完成构建/前向反向冒烟。统一协议：clean_split_v2、pretrained=False、显式 `freeze:`（全参可训练+BN 统计冻结）。待队列执行 |
| A5 | R2-9 DHF 与 CoordAtt 未拆分 | 补控制实验：标准 ResNet-50、仅 CoordAtt、仅 DHF、CoordAtt+DHF（其它保持一致） | DONE | C1 CoordAtt-only 0.2986 / C2 DHF-noCoordAtt 0.2680≈base mean 0.2691 / C3 full 0.2810(seed0) 3-seed mean 0.2887±0.0112；证实旧 DHF 本身≈无效、增益主要来自 CoordAtt/容量（详见 `revision/REVIEW_COMPLIANCE_AUDIT.md`）。需据此改写论文结论 | 控制组已落地：C0=`v2_dcca_mal_seed0`（无 DHF/CoordAtt）、C1=`v2_coordatt_only_seed0`（仅 CoordAtt，dense_stages=[] + coordatt_stages=[4,5]）、C2=`v2_dhf_nocoordatt_seed0`（DHF 去 CoordAtt）、C3=`v2_full_seed0`（CoordAtt+DHF）；均在 `experiments/queue.yaml` |

## 第二优先级（B 级：方法与实验细节）

| ID | 审稿意见 | 动作 | 状态 | 证据/备注 |
|---|---|---|---|---|
| B1 | R1-5, R2-2, R3-2, R3-1 DHF 动机/细节/术语 | 明确 DHF 是跨深度/跨残差块特征聚合而非视频时序；补充 Slice_mem 通道比例、历史缓冲区更新规则、⊕ 定义、窗口约束、各 stage 层数、额外参数量/计算量；与 Attention Residuals / DenseFormer 对比 | DOING | 代码事实已核对并写入 `revision/DHF_VERSION_AUDIT.md` / `DHF_REDESIGN.md` / `idea-stage/IDEA_REPORT.md`；论文正文/图表/额外 FLOPs 待改 | 代码：`PResNet_dense.py` |
| B2 | R1-6, R2-2, R3-3 DCCA 公式/配置 | 修正式(13)逆 DCT；明确逐通道 DCT、频率掩码 `r_h/r_w` 取值与理由、C3/C4 是否同阈值、ChannelAttn 实现、alpha/beta 初始化与优化；补图 6 与实际特征图关系说明 | DOING | 代码事实已核对；ratio 敏感性 r=0.10/0.20/0.30 已跑（0.2774 / mean 0.2856 / retry 0.2957，单 seed）；正文/公式/图 6 待改 | 代码：`HS_FPN.py`、`hybrid_encoder.py` |
| B3 | R1-7, R2-2, R3-4 MAL 理论与 gamma | 推导/梯度分析 `q^gamma` 对低质量匹配的影响；给出 gamma 取值、选择依据、调参过程与敏感性实验；回应"减少平衡超参"表述 | DOING | gamma 6 档 sweep 完成（单 seed 非单调，g=0.5 AP 0.2932 最好，g=2.0 0.2696）；缺多 seed、梯度推导、正文改写 | 代码：`deim_criterion.py`；gamma 当前配置 2.0 |
| B4 | R1-8, R3-6 精度-速度-复杂度权衡与协议 | 补参数量/FLOPs/显存/FPS；明确硬件(RTX 5070 12GB)、输入分辨率、batch、精度(AMP)、warm-up、是否含前后处理；谨慎讨论权衡，不称"全面优于" | TODO | FPS 测量脚本需新建 |
| B5 | R1-9, R2-3 缺少火焰专用方法对比 | 在统一数据划分/输入分辨率/预训练/评估协议下对比 IFS-DETR、FTA-DETR、YOLOv9-CBM（或说明不可复现原因与协议差异） | TODO | 需检索方法代码/权重 |
| B6 | R1-11 误检分析无依据 | 给出 FP 分类统计流程、样本定义与代表性示例；重点分析车灯、强光、焊接电弧、反射、蒸汽等困难负样本 | TODO | 旧统计 58%/26% 来源待查 |
| B7 | R2-8 目标尺寸统计与小目标结论 | 用原始标注重新统计尺寸分布（定义峰值/均值/中位数/众数）；补小/中/大目标分组 AP、Recall、漏检率 | DOING | `tools/eval_unified.py` 已输出 APs/APm/APl、ARs/ARm/ARl（新 test 结果评估中）；原始标注尺寸重统计、图 7 与小目标结论改写待做 | 纠正图 7 描述 |
| B8 | R1-14 应用关联与过强表述 | 收敛"适用于城市/工业/森林部署"为"在所构建数据集上具有潜在应用价值"；补目标场景与采集挑战讨论 | TODO | 写作修订 |

## 第三优先级（C 级：写作/图表/引用/排版）

| ID | 审稿意见 | 动作 | 状态 | 证据/备注 |
|---|---|---|---|---|
| C1 | R2-6, R3 图 9 注意力分布解释 | 删除"双峰/0 和 1 集中/离散选择"不实描述；改为实际分布（约 0.40–0.60，中心 0.5）；EGR 区间 [0.49,0.51] 过窄，补阈值敏感性/方差/熵分析 | TODO | 图 9 / `outputs/paper_figures` |
| C2 | R1-12 图 1 与任务不匹配 | 替换为数据集中真实火焰图像+检测框/类别/置信度；标出 DHF/DCCA/MAL 与特征流 | TODO | 新建图 |
| C3 | R2-10, R3-1 引用错配/创新边界 | 逐条核对 [25]、[27]、[31] 与正文描述；相关工作明确与最接近方法在机制/操作层级/损失设计上的差异 | TODO | 核对参考文献原文 |
| C4 | R2-1, R1-13, R3-5 排版/公式变量未定义 | 修复断词/排版；逐式检查式(1)-(13)变量定义与符号一致性；核对图表单位/重复题注/字体 | TODO | 英文定稿 |
| C5 | R1-1, R2-2, R3-1 创新性表述 | 与最相关方法技术差异表；强调组件针对火焰视觉特性的适配与联合贡献（不夸大为全新机制） | TODO | 与 B1/B2/B3/C3 联动 |
| C6 | R1-3, R1-14 泛化结论 | 补跨来源测试或独立数据集评估（若可行），否则收敛泛化表述 | TODO | 与 A2 联动 |

## 返修回复信

| ID | 内容 | 状态 | 证据/备注 |
|---|---|---|---|
| R-1 | 逐条回复 31 条意见（结构：意见摘要 → 修改动作 → 位置/证据） | N/A | 用户确认后续转投，本轮不写 response letter；相关证据仍保留在 `REVIEW_COMPLIANCE_AUDIT.md` 供改稿使用 |
| R-2 | 修订稿全文英文定稿 + 图表/引用/数字一致性核查 | DOING | 后续转投前完成；本轮先产出 `revision/METHOD_SPEC.md`、新图 `revision/figures/*`、评估/分析产物；不做本轮 response letter |

## 进度日志

- 2026-12-17：建立返修总表、实验矩阵；安装 ARIS 技能；配置项目上下文。

- 2026-12-17（续）：用户确认 clean_split_v2、pretrained=False、统一全参训练+显式 freeze 记录；完成 A2 新划分与 A3 统一评估脚本、A1 核查；生成 paper_v2 配置与队列，冒烟测试运行中。
- 2026-12-18：安装 ARIS `lit-search` 组（arXiv/OpenAlex/Semantic Scholar/web-debug-search 等，共 58 skills）；新增 `revision/FAILURE_DIAGNOSIS.md`（模块无效/负收益/噪声内时的自主根因诊断与文献/源码核验协议，含 DHF/DCCA/MAL 源码核对与候选修正 pilot）；主队列继续运行（`v2_base_seed0` running）。
- 2026-12-19：主队列完成 10/23 个 run（core 8 组合 + CoordAtt/DHF 控制组），`v2_base_seed1` 运行中；seed0 初步结果（val best，单 seed，待多 seed 确认）见 `revision/EXPERIMENT_MATRIX.md` §9。关键信号：DHF 无 CoordAtt 时相对 base 几乎为 0（+0.0008 AP），DHF-only 的增益主要来自 CoordAtt；DCCA/MAL 表现为 AP50↑、AP75↓ 的权衡；无 test 评估，未下最终结论。
- 2026-12-19（续）：完成 DHF 文献/源码调研（DenseFormer / Attention Residuals / Hyper-Connections / MUDDFormer）与快速改进实现：`AttnResHistoryFusion` + `dense_memory_mode=replace`，新增 2 个 pilot 配置与 `experiments/queue_pilot_attnres.yaml`；详见 `revision/DHF_REDESIGN.md` 与 `EXPERIMENT_MATRIX.md` §10。CPU 冒烟通过，未干扰主队列；设 tmux `attnres_pilot_queue` 等待主队列结束后自动串行运行 pilot。
- 2026-12-19（续2）：核对所有 DHF 历史版本与旧实验 checkpoint：当前 paper_v2 `conv`/`full` 使用的 `Conv_Channel_HistoryFusion2` 与旧最优 `Channel_memory_fuse3_MAL`（val 0.5755）state_dict 完全一致；`FixedQueryHistoryFusion` 当前分支B被注释，与旧 checkpoint 有漂移；新增 `revision/DHF_VERSION_AUDIT.md`（版本映射 + 视频流/时序记忆融合调研 + ConvGRU/write-gate 候选）。
- 2026-12-21：主队列 22/23 完成（仅 `v2_dcca_r03_seed0` 运行中）；3-seed 结果：base 0.2691±0.0026、DCCA 0.2856±0.0169、full 0.2887±0.0112（full vs base 3 seed 全正 +0.0196）；DHF 无 CoordAtt 仍≈base；MAL gamma sweep 单 seed 非单调（g=0.5 最好 0.2932，但 best_epoch 早峰噪声）；AttnRes pilot 仍在 tmux 等待主队列结束自动启动。详见 `revision/EXPERIMENT_MATRIX.md` §12 与 `revision/results_summary.md`。

- 2026-12-22：主队列等效 23/23 完成（含 r03 retry）+ AttnRes 2 pilot 完成；完成逐条审稿符合性审计 `revision/REVIEW_COMPLIANCE_AUDIT.md`（31 条：满足 3、部分满足 19、未满足 9）。统一 val/test 评估 `tools/eval_runs.py` 进行中（25 done runs）。未满足项主要为火焰专用方法对比、误检分析、速度 benchmark、图 1/6/7/9 重绘、公式/引用/排版与全部回复信写作。

## 下一步工作安排（2026-12-22 制定）

按“先固化证据 → 再补关键实验 → 同步开展可并行的文稿工作 → 最后写回复信/审计”的顺序执行；单卡 RTX 5070 串行，所有训练只走 `paper_v2/` + `queue*.yaml` + `run_queue.py` + registry。

### Phase A：收口评估（0.5 天内，CPU/轻量 GPU）
1. 等 `tools/eval_runs.py` 跑完（25 个 done run），核对每个 `eval_val.json` 与训练日志一致，检查全部 `eval_test.json`；
2. 生成并复核 `revision/paper_v2_results.csv`（COCO 12 指标 + AR50 + P/R/F1@0.73 + best-F1 + 参数量），更新 `revision/results_summary.md` / `EXPERIMENT_MATRIX.md` / `REVIEW_COMPLIANCE_AUDIT.md`；
3. 提交 run 快照（`experiments/runs/<id>/eval_*.json`、`pred_*.json` 仅保留需要的摘要）与 registry；检查远端恢复情况再 push。

### Phase B：关键补实验（约 2–3 天，单卡串行，每个 150 epoch ≈ 3.5 h，全部先 1)配置 + 显式 freeze）
优先级从上到下，先跑确认性实验，再决定是否探索新机制：
1. **AttnRes 确认**：`v2_dhf_attnres_nocoordatt` 补 seed1/2（2 runs ≈ 7 h）；若均值仍优于 C0/C2 且 AP50/APs 优势稳定，再决定是否作为新 DHF 方案；如需 full 版再补 `v2_full_attnres` seeds。
2. **MAL γ 复核**：`γ=0.5`（当前单 seed 最好 0.2932）与 `γ=2.0` 各补 seed1/2（约 4 runs ≈ 14 h；或先各 1 seed 再定）；确定论文采用的 γ 与“移除 α”表述；若保留 γ=2.0，需明确单 seed 不支持最优性。
3. **DCCA ratio 复核**（可选但审稿人 R3-3 关注）：`r=0.30`（retry 单 seed 0.2957）补 seed1/2；`r=0.20` 已 3 seeds；确定论文 r_h=r_w 取值与理由。
4. **归因控制补强**：同参数量加宽 backbone / zero-history control（I12，1–2 runs ≈ 4–7 h），与 C0–C3 一起写入控制表。
5. **条件性新机制探索**（仅在 AttnRes 多 seed 仍不足时）：按 `idea-stage/IDEA_REPORT.md` 依次 I1 Delta-AttnRes（2 配置 ≈ 7 h）→ I3 ConvGRU（2 配置 ≈ 7 h）；沿用既定判读标准，不达标不继续扩 seed。

### Phase C：可并行（CPU/写作，不依赖 GPU 队列）
1. **B4 速度/复杂度协议**：写 `tools/benchmark_speed.py`（512×512、batch=1、FP32/AMP、warmup、是否含前后处理），对 base/DCCA/DHF/full/AttnRes 及对比方法统一测 Params/FLOPs/显存/FPS，替换 Speed(%) 为 FPS 并写协议。
2. **B6 误检分析**：用 Phase A 的 `pred_test.json` + 固定阈值/匹配规则重算 FP 分类（背景/重复/定位）与困难负样本（车灯、强光、焊接电弧、反射、蒸汽/类烟）统计与示例图；修正旧 58%/26% 来源说明。
3. **B7 尺寸分析**：用 clean_split_v2 原始标注重算 bbox 分布（明确峰值/均值/中位数定义），结合 `eval_unified` 的 APs/APm/APl、ARs/ARm/ARl 改写图 7 与“小目标”结论。
4. **B5 火焰专用方法对比**：检索/复现 IFS-DETR、FTA-DETR、YOLOv9-CBM；能拿到代码权重则同 clean_split/同评估协议重训（预计 1–3 天额外 GPU，按复现难度排后）；不能则引用原论文数值并明确协议差异。
5. **文稿修订（B1/B2/B3/B8/C1–C6）**：
   - DHF 改名为跨残差块/跨深度历史聚合；写清 ratio=0.25、stages{4,5}、7 融合、buffer/⊕/无窗口/detach、参数量与 FLOPs；若用 AttnRes 新方案，写清逐像素 depth softmax+replace+零初始化及与 AttnRes/XAttnRes/Delta AttnRes 差异；
   - DCCA 修正式(13) 逆 DCT，补逐通道 DCT、r_h/r_w 取值理由、C3/C4 同阈值、ChannelAttn 细节、α/β 初值与优化、图 6 说明；
   - MAL 补 q^γ 梯度分析、γ 取值与 sweep 表（含多 seed 结果）、回应“减少 α”表述；
   - 重写 Abstract/Intro/Results/Conclusion，删除旧泄漏数字与“三模块独立有效/绝对优于”表述，按新 clean 结果收敛贡献与泛化边界；
   - 图 1 换火焰样例；图 9 按实际分布/方差/熵/阈值敏感性重写；图 6/7 按新统计重做；公式 (1)–(13) 变量统一；核对 [25]/[27]/[31] 及全部引用；修排版断词。
6. **回复信与审计**：按 `revision/REVIEW_COMPLIANCE_AUDIT.md` 31 条逐项写 response letter（意见→动作→位置/证据），只引用 `experiments/runs/<id>/eval_*.json` / `result.json`；定稿前跑 `/paper-claim-audit`、`/citation-audit`、`/integrity-forensics`（或对应人工核查）。

### 关键决策点（Phase B 结束后）
- 若 AttnRes 新 DHF 3 seeds 后仍只有 AP50/APs 增益、AP75/AR 不如 C0：论文应如实定位为“跨深度历史注意力改善 AP50/小目标”，并把 CoordAtt 作为显式模块拆分报告（不再宣称旧 DHF 独立贡献）；
- 若完全不优于 C0/C2：按 `FAILURE_DIAGNOSIS.md` 进入 I1/I3 或调整论文主线（DCCA/MAL + 评估协议修正），不强行保留无效模块。
- 所有最终数字以 clean_split_v2 + val 选模 + test 一次性评估为准；旧稿 57.3–60.6/90% 系列数字整体废弃。
- 2026-12-22（Phase A 收口）：`tools/eval_runs.py` 完成 25 个 done v2 run + r03 retry 的统一 val/test 评估，`revision/paper_v2_results.csv` 已生成（val AP 与训练日志 0 处偏差>2e-3）；test 一次性评估完成。Phase B 确认队列 `experiments/queue_confirm.yaml`（8 runs：AttnRes noCoordAtt seed1/2、MAL gamma 0.5/2.0 各 seed1/2、DCCA r=0.30 seed1/2）已建好配置并 dry-run 通过，准备串行启动。
- 2026-12-23：完成 AttnRes 版 DHF 结构与设计缺陷审计：`revision/ATTNRES_DESIGN_AUDIT.md`（对照 AttnRes/Block AttnRes/XAttnRes/Delta AttnRes/HC/MUDDFormer/DenseFormer；列出 D1–D10 缺陷：输出非凸组合+零投影、累积候选冗余、replace 与 CoordAtt/容量混杂、25% 通道切片、仅深层 stage、无注意力熵诊断等；给出 P0 诊断→P1 最小修正/Delta 候选/控制→P2 扩展的验证计划）。
- 2026-12-24：确认队列 8 runs 全部完成，统一 val/test 评估已全部生成（`revision/paper_v2_results.csv` 34 行；33 done runs 全部有 eval_val/test）；关键：DCCA r=0.30 val 0.2996±0.0073/test 0.2777±0.0196，MAL γ=0.5 val 0.2935±0.0023/test 0.2589±0.0122（γ=2.0 test 0.2639±0.0133，val/test 有分歧），AttnRes 3-seed val 0.2869±0.0092/test 0.2519±0.0212 无净收益。快照提交 `5eb49b9`。
- 2026-12-25：电脑重启后检查：所有训练/评估已在上次关机前完成，无丢失；无训练进程。完成 Phase C 初步产物：`revision/benchmark_speed_fp32.json`（+fp16 运行中）、`revision/clean_test_report.md/json`（B6/B7 统计与 FP 分解）、`tools/analysis/clean_test_report.py`。更新 `results_summary.md`、`EXPERIMENT_MATRIX.md`、`REVIEW_COMPLIANCE_AUDIT.md`。下一步：按合规审计推进 Phase C 剩余（benchmark 表格、困难负样本示例、火焰专用方法对比、文稿公式/图/引用与回复信）；DHF 新机制（I1/I3）暂缓，先完成既有主线。
- 2026-12-25（续）：P0 AttnRes 注意力权重诊断完成（`revision/attnres_alpha_diagnostics.md/json`）：在训练好的 `v2_dhf_attnres_nocoordatt_seed0` 上，7 个融合模块的 depth-attention 归一化熵均≈1.0000、mean max alpha≈1/T（几乎完全均匀），query 范数仅 0.05–0.33、logit 被 `1/sqrt(C_m)` 缩小 → 证实 D1/D2/D6/D8：AttnRes v1 退化为均匀平均历史，未学出深度选择。据此实现最小修正 AttnRes v2（`attnres_v2`：凸组合 gate、去掉 1×1 out_proj/1/sqrt 缩放、query/gate wd=0）与 pilot 配置 `v2_dhf_attnresv2_nocoordatt_seed0.yml`（params 46.684M，CPU/GPU smoke + optimizer 4 groups 通过），queue `experiments/queue_attnresv2.yaml` 启动（约 3.5h）。

- 2026-12-25（续3）：接入 GitHub AI2 审阅分支（`experiment/ai2-recall`、`experiment/ai2-dhf-controls`、`experiment/ai2-dcca-region`）；`pipeline/pre_experiment_pull.sh` 升级为扫描全部 `experiment/*` 分支并镜像 `revision/github_review/<slug>/`；已读取最新 AI2_RECALL：暂停旧 18/24 项批量训练、复用既有结果、修正 eval_unified 负图 FP 统计、优先做推理后重排/误报核验，不中断当前 `v2_dhf_attnresv2` 运行。
- 2026-12-25（AI2 远端审阅同步）：已执行 `pipeline/pre_experiment_pull.sh` 拉取 GitHub `experiment/*` 审阅分支，读取最新 `experiment/ai2-recall@02782d9/AI2_RECALL.md`（AI2_DCCA_HANDOFF / AI2_HANDOFF 均暂停旧训练清单）。按其要求：
  1. 修复 `tools/eval_unified.py` 负图漏计 PRF bug（all-images-v2，COCO 指标不变），用 `tools/backfill_prf.py` 从已保存预测回填 66 个 eval 文件并保留 legacy 值；更新 CSV 与 clean_test_report（旧 P/R/F1/best-F1 阈值不再引用）；
  2. 运行唯一候选“重叠框支持度重排”脚本（复制自审阅分支）：unit tests 6 OK；seed0 `v2_dcca_r03_seed0_retry` val 结果 delta_tp=+1 (<2) → 按停止规则停止，不跑 seed1/2、不重训、不访问 test；记录 `revision/AI2_RECALL_RESPONSE.md`；
  3. 不中断进行中的 `attnresv2_queue`（收到反馈前已启动）；不启动任何新训练；local main 提交 `b9a6cfa` 已通过镜像仓库 `publish_to_github.sh` 推送到 GitHub `experiment/validation-audit@a822897`（旧 Forgejo remote 仍不可用）。
- 2026-12-26：`v2_dhf_attnresv2_nocoordatt_seed0` 于 12-25 23:16 完成（150 epoch，best_ep=134）：val AP 0.2637 / AP50 0.5763 / AP75 0.2118 / APs 0.0420（统一 val-only 评估，遵循 AI2_RECALL 不访问 test；`experiments/runs/v2_dhf_attnresv2_nocoordatt_seed0/eval_val.json`）。P0 诊断（`revision/attnres_v2_alpha_diagnostics.md/json`）显示 stage4 各模块归一化熵仍 0.9998–0.9999、max α≈1/T（近乎完全均匀），stage5 略降（0.931–0.953）仍接近均匀 → 最小修正未解决退化；结论：AttnRes v1/v2 均不作为论文主贡献，停止在该方向追加训练（遵守 AI2_RECALL 不启动新训练）；后续转向 Phase C 文稿/对比/回复信。

- 2026-12-26（续）：用户确认后续转投、不写本轮 response letter；继续按审稿意见自动化改稿证据。已补充 B7 分布图（`revision/figures/bbox_distribution_clean_split_v2.png` + `bbox_distribution_clean_split_v2.json`）、B6 FP/负样本可视化（`revision/figures/fp_examples_*.png`、`negative_test_images.png`、`tools/analysis/make_revision_figures.py`）、方法/公式/超参数/评估口径技术规范 `revision/METHOD_SPEC.md`（含修正后的 IDCT 公式、DCCA/MAL 实现、all-images-v2 指标定义、benchmark 协议与结果表、B6/B7 统计）；B5 火焰专用方法对比与英文稿件正文修订留待后续。
- 2026-12-26（续2）：完成 B5 火焰专用方法对比调研 `revision/FIRE_METHODS_COMPARISON.md`（IFS-DETR/FTA-DETR/YOLOv9-CBM 官方代码/数据入口、原报告指标、与 clean_split_v2 单类 fire 协议的差异与同协议复现方案）；B5 目前为调研+方案，尚未同协议复现，不能把不同数据集数字直接混表。远端镜像已同步。
- 2026-12-28：抽取/核对投稿 PDF 与中文稿全文（29 页），新增 `revision/PDF_CLAIM_AUDIT.md`：逐项列出旧稿需改写的协议/事实（test 选模表述、640→512、lr 1e-4→2e-4 flatcosine、增强/Mosaic 不符、baseline 组件、旧 0.937/0.914/58%/26% 等数字、时序术语、EGR、小目标/图 7、表 2/3 Speed 单位、图 1、IDCT 公式、式(1)-(7) 变量）、参考文献核对结论（[25] 描述与题名不符；[31] 应为 [27] Attention Residuals；[28] DenseFormer venue/year 待改；[27] 作者核对）及新结果替换表。C3/R2-10 等引用核对进入“已定位、待稿件改写”状态；未改英文稿源文件。
- 2026-12-29：新增 `revision/B6_HARD_NEGATIVE_REVIEW.md`（目视核验 11 张 test 负样本：强光/反射/烟雾/蒸汽/车灯/红色消防栓；发现 `fire_0_34.jpg` 为清晰火灾图但旧标注是 category-id 0 空占位被过滤成负样本，建议核实/敏感性报告；统计各模型在负样本图上的 FP 触发）与 `revision/REVISED_MANUSCRIPT_DRAFT_EN.md`（基于审计的可直接替换英文稿件章节草稿：数据/协议、指标定义、DCCA/MAL/DHF 方法、表 2/3 新结果、尺寸/误检/Limitations、参考文献修正；贡献定位需作者在转投前选择 Option A/B）。未修改原投稿 PDF/中文 docx；未启动新训练。
- 2026-12-30：继续改进 DHF。诊断 v2 checkpoint 发现 gate_logit 几乎未动（σ≈0.053）、query 范数 0.07–0.31，根因是候选切片高度相关使 `mix−current≈0`、梯度退化（D2）。据此实现 v3 中心化候选（`attnres_center`：d_t=v_t−current，小随机 query，scalar gate；`attnres_center_mean`：均匀权重对照），新增两配置与 `experiments/queue_attnres_center.yaml`（2 runs ≈7h，val-only，不访问 test），已通过构建/前向反向 smoke，准备串行启动；详见 `ATTNRES_DESIGN_AUDIT.md` 2026-12-30 节。
- 2026-12-30（续）：DHF v3 center/centermean seed0 完成（val-only）：center AP 0.3085/AP50 0.6390/AP75 0.2807（当前最高，但 α 熵仍≈0.9998、gate≈0.05、query 未明显学习），centermean 0.2818/0.6197/0.2147；单 seed 不能区分中心化残差收益与 seed/初始化差异。已建 seed1/2 确认队列 `experiments/queue_attnres_center_seeds.yaml`（4 runs ≈14h，val-only）准备运行；新结果/诊断见 `ATTNRES_DESIGN_AUDIT.md`、`attnres_center_alpha_diagnostics.md/json`。
- 2026-12-30（续2）：新增 DHF v4 Delta-AttnRes（attnres_delta，邻块差分候选 + depth softmax + scalar gate）与 full center（center+CoordAtt）配置，queue_attnres_next.yaml 已建好（2 runs ≈7h）；waiter 脚本将在 center seeds（4 runs）结束后自动串行启动；两个配置 forward/backward smoke 通过。
- 2026-12-31：v3 seeds + v4 全部完成（val-only，无 test）：center 3-seed val AP 0.2880±0.0178 vs centermean 0.2837±0.0037（仅 1/3 配对为正，未达门槛，α 仍均匀→学到的路由无稳定收益）；full center seed0 0.3038/AP50 0.6323/AP75 0.2492（单 seed，待多 seed+full centermean 对照）；delta v4 seed0 0.2903/0.5965/0.2320（无显著增益）。所有统一 val eval 已生成并核对与日志一致；详见 `ATTNRES_DESIGN_AUDIT.md`。
