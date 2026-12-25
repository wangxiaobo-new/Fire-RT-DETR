# 审稿意见逐条符合性审计（MEAS-D-26-21771）

> 日期：2026-12-22
> 依据：`论文待改/Comments for author of MEAS-D-26-21771.txt`（3 位审稿人共 31 条）、
> `revision/REVISION_PLAN.md`、`revision/EXPERIMENT_MATRIX.md`、`revision/results_summary.md`、
> `experiments/registry.csv`、`experiments/runs/<id>/{result.json,eval_*.json}`。
> 判定口径（严格，不使用稿件尚未写入的内容作为完成依据）：
> - **满足**：审稿人要求的事项已有可核验证据/流程，可直接写入回复信；
> - **部分满足**：已有数据/代码事实/设计，但缺多 seed、补充实验、稿件正文或表图更新；
> - **未满足**：尚未开展。
> 说明：统一 val/test 评估 `tools/eval_runs.py` 正在后台运行（2026-12-22 22:17 启动，检查时 9/25 run 已有 `eval_test.json`），
> 因此涉及新 test 指标的行暂按"评估进行中"记录，完成后需更新本表状态。

---

## 一、Reviewer 1（14 条）

| 编号 | 审稿意见要点 | 当前证据 / 已完成工作 | 状态 | 缺口 / 是否满足要求 |
|---|---|---|---|---|
| R1-1 | 创新性不足（DHF/DCCA/MAL 多为已有技术组合） | clean_split 下重新做消融；DHF 控制组证明旧 DHF≈无效；AttnRes/Delta-AttnRes/ConvGRU 等新方案调研与筛选（`idea-stage/IDEA_REPORT.md`、`revision/DHF_REDESIGN.md`）；但新的有效机制尚未得到多 seed 正向证据 | 部分满足 | 创新性论证/相关工作重写未做；旧 DHF 无效反而削弱原贡献；需按 new results 调整贡献表述或找到有效新机制 |
| R1-2 | 测试集参与选模型/信息泄漏 | 核查代码：`det_solver.py` 按 `val_dataloader` 选 `best_stg1/stg2`；旧文字是误写但旧图表确实混用 test+last.pth（`docs/AGENT_HANDOFF.md` §4.1、`outputs/audit/legacy_MAL_best_stg2_*.json`）；新流程 `tools/eval_unified.py` 强制 val/test 分离、test 一次性；`eval_runs.py` 正在统一生成 val/test 结果 | 满足（方法层面） | 需在修订稿 4.2 节改写为"按验证集选模型"，并替换所有旧数字/图 |
| R1-3 | 数据集规模/来源/泄漏/去重/划分不透明 | `scripts/build_clean_split.py`、`revision/data_audit.md`、`revision/data_split_v2_manifest.json`：旧划分 332/780 组跨子集、13 md5 重复、49 pHash≤4 近重复；新划分 train 593 组/1611 图，val/test 各 74 原图，跨子集重叠=0；按来源分层并给出统计 | 部分满足 | 无独立外部数据集/跨来源测试；唯一原图仅 780 张、test 74 图/87 实例仍偏小；需收敛泛化表述并在文中补充数据来源表 |
| R1-4 | 消融实验不足（缺单模块/组合/P/R/计算成本） | 8 组合消融 + C1/C2 控制全部完成；base/DCCA/full 各 3 seeds；`revision/results_summary.md`、`experiments/runs/*/result.json`；AttnRes/ratio/gamma 补充实验完成 | 部分满足 | DHF-only、MAL-only、组合、控制组仍单 seed；P/R/F1/AR/参数量/FLOPs/FPS 的正式论文表未整合（评估进行中）；结论显示 DHF/MAL 贡献弱，需据实重写 |
| R1-5 | DHF 动机/实现细节不清，"时序"术语误导 | 已核对代码并写入 `revision/DHF_VERSION_AUDIT.md`、`revision/DHF_REDESIGN.md`：跨残差块（非视频时序）、ratio=0.25、无窗口、无 detach、stage {4,5} 共 7 个融合模块、⊕ 为写入 buffer、旧/新融合实现与参数量 | 部分满足 | 论文文字/图/术语尚未修改；额外 FLOPs/计算成本未完整测量；与 Attention Residuals/DenseFormer 的对比需写入正文 |
| R1-6 | DCCA 公式不完整、逐通道/掩码 r_h,r_w/图 6 说明 | 代码事实已核对：逐通道 DCT、C3/C4 均 ratio=(0.20,0.20)、SCSAPlug PCSA/α,β=0.5（`docs/AGENT_HANDOFF.md` §3）；r=0.10/0.20/0.30 参数敏感性已跑（单 seed：0.2774 / mean 0.2856 / retry 0.2957） | 部分满足 | 式(13) IDCT 修正、逐通道/参数定义、图 6 与真实特征图关系、正文修改均未完成 |
| R1-7 | MAL 理论依据不足（q^γ、γ 取值/选择/敏感性、"减少超参"说法） | γ 敏感性 6 档已完成（ΔAP：g0.5 +0.0241, g1.0 −0.0093, g1.5 +0.0090, g2.0 +0.0004, g2.5 −0.0128, g3.0 −0.0093；单 seed，非单调）；代码核对：同一 γ 同时用于目标与负样本权重 | 部分满足 | 缺梯度推导/优化行为分析；γ=2.0 无最优性证据；缺多 seed 与正文改写；"移除 α"需澄清（配置 alpha 不作用于 MAL） |
| R1-8 | 精度-速度-复杂度权衡与 Speed 单位/测量协议 | 参数量已测（base 43.66M / DCCA 46.68M / DHF 44.99M / full 48.01M）；训练日志含 FLOPs（如 base 81.28 GFLOPS，待统一核对 512 输入）；Speed 列疑似 FPS 已定位 | 部分满足 | FPS/显存/FLOPs 统一 benchmark 脚本与协议尚未建立/运行；论文表中 Speed 单位与协议未改；权衡讨论未重写 |
| R1-9 | 缺少火焰检测专用方法对比（IFS-DETR/FTA-DETR/YOLOv9-CBM） | 未开展；旧 `outputs/yolo_comparison` 仅有 YOLO scratch 自训结果 | 未满足 | 需在统一 clean_split/协议下复现或引用并说明协议差异；工作量较大 |
| R1-10 | 指标定义/数值冲突（0.937/0.903、F1 0.913/0.914、Recall 0.692 vs AR） | `tools/eval_unified.py` 完成并验证（旧 val 复算与日志一致；旧 test 复算证明混用 last.pth/test）；定义 COCO 12 指标+显式 AR50+固定阈值 P/R/F1；`eval_runs.py` 正在给全部新 run 生成 val/test JSON | 部分满足 | 新数字结果尚在生成；摘要/表格/正文/图所有数值尚未统一替换，AR50/Recall 定义尚未写入稿件 |
| R1-11 | 误检分析无依据（58%/26% 无统计流程/样本/困难负样本） | 找到旧 `tools/analysis/detection_diagnostics.py` 与 `outputs/error_breakdown_error_summary.json`（旧阈值未记录，0.73 复算计数不同）；新 `pred_test.json` 正由 `eval_runs.py` 生成 | 未满足（仅定位问题） | 需基于统一 clean test 预测固定阈值/匹配规则重做 FP 分类统计，并给出车灯/强光/电弧/反射/蒸汽等困难负样本示例 |
| R1-12 | 图 1 沿用马车示例 | 未做 | 未满足 | 需用数据集火焰图 + 检测框/类别/置信度重绘，标出 DHF/DCCA/MAL 与特征流 |
| R1-13 | 公式/网络结构/可复现性不足 | 代码事实已系统核对并记录（`docs/AGENT_HANDOFF.md`、`revision/DHF_VERSION_AUDIT.md`、`revision/DHF_REDESIGN.md`、`revision/FAILURE_DIAGNOSIS.md`） | 部分满足 | 稿件数学符号、式(1)–(13) 变量、公式/图/代码一致性尚未逐条修订；需补完整超参表 |
| R1-14 | 与 Measurement 读者应用关联不足/表述过强 | 数据审计与 clean_split 让泛化表述更需收敛；尚未改稿 | 未满足 | 需补目标监控场景/采集挑战讨论，并将城市/工业/森林部署表述收敛为"在所构建数据集上具有潜在价值" |

## 二、Reviewer 2（10 条）

| 编号 | 审稿意见要点 | 当前证据 / 已完成工作 | 状态 | 缺口 / 是否满足要求 |
|---|---|---|---|---|
| R2-1 | 排版/断词严重 | 未做 | 未满足 | 英文稿重排/断词/图表格式检查未开展 |
| R2-2 | 创新性有限（DHF≈Attention Residuals/DenseFormer，DCCA 组合已有，MAL 改 VFL；DHF/MAL 增益小） | 新消融证实 DHF/MAL 贡献弱；文献/idea 调研覆盖 DenseFormer、AttnRes、XAttnRes、Delta AttnRes、HC、MUDDFormer 等（`idea-stage/IDEA_REPORT.md`）；AttnRes 改进 pilot 完成但无明确净收益（nocoordatt 0.2908 vs C0 0.2903；full_attnres 0.2742） | 部分满足 | 尚未形成能支撑"创新点"的稳定正向结果；需在论文中诚实定位为适配/改进并补最相关方法对比表，或继续探索有效新机制 |
| R2-3 | 缺近期火焰专用方法对比（IFS-DETR/FTA-DETR/YOLOv9-CBM） | 同 R1-9，未开展 | 未满足 | 同上 |
| R2-4 | 测试集泄漏（4.2 节明确写测试集选模型） | 同 R1-2：代码按 val 选模，旧图/表混用来源已查清；新流程强制 val/test 分离 | 满足（方法层面） | 需改 4.2 节文字并统一重报全部结果（test 评估正在跑） |
| R2-5 | AP50/AR50 关系矛盾（AP50=0.937 > AR50=0.924） | `tools/eval_unified.py` 显式定义 AR50 = COCOeval iouThrs=[0.5], maxDets=100 的 max recall；旧矛盾定位为旧 AR50 定义/产物混用 | 部分满足 | 新表数值待评估完成；需在稿件中明确 AP50 与 AR50 定义并核对所有数字 |
| R2-6 | 图 9 注意力分布与"双峰/0-1 集中/离散选择"不符；EGR 区间过窄 | 已核对 `plot_history_selection.py`：EGR = 100% − 权重在 (0.49,0.51) 内比例，sigma≈0.5 使 ~75% 是算术结果；新 DHF/AttnRes 尚未输出新的注意力分布图 | 未满足（仅定位问题） | 需删除不实表述、重画图 9（实际分布/方差/熵/阈值敏感性 + 随机初始化对照）并改写 4.3.1 节 |
| R2-7 | 数据集来源/拆分标准不透明、随机拆分可能同源重叠 | 同 R1-3：clean_split_v2、来源分布、去重与分组划分、manifest/审计报告已完成 | 部分满足 | 数据层已解决；但视频连续帧/场景分组无元数据可追溯，仅能按原图 stem+md5+pHash 分组；需在稿件中明确说明并补充来源表 |
| R2-8 | 目标尺寸分析与图 7 不一致；"小目标提升"无指标支持 | `eval_unified.py` 输出 APs/APm/APl、ARs/ARm/ARl；旧 bbox 分布图/统计 json 存在；新 test 评估进行中 | 部分满足 | 需用原始标注重算尺寸分布（定义峰值/均值/中位数/众数）、重画图 7、给出小/中/大分组表并据此改写小目标结论 |
| R2-9 | DHF 与 CoordAtt 混杂，未拆分归因 | 已完成 C1 (CoordAtt-only 0.2986) / C2 (DHF noCoordAtt 0.2680≈base mean 0.2691) / C3 (full 0.2810 seed0；3-seed mean 0.2887±0.0112) 控制实验 | 满足（实验证据） | 结果**证实**审稿人质疑：旧 DHF 本身≈无效、增益主要来自 CoordAtt/容量；必须据此改写论文结论（不能仅补一句实验），或采用新机制并重新验证 |
| R2-10 | 引用 [25] 与 Shinde 描述错配；[31]/[27] Attention Residuals 引用疑似错配 | 未核对（本轮只完成 DHF 相关文献调研，未逐条核对稿件参考文献） | 未满足 | 需逐条对照原文核对 [25]/[27]/[31] 及全文引用 |

## 三、Reviewer 3（7 条）

| 编号 | 审稿意见要点 | 当前证据 / 已完成工作 | 状态 | 缺口 / 是否满足要求 |
|---|---|---|---|---|
| R3-1 | 相关工作未明确创新边界（机制/操作层级/损失设计差异） | `idea-stage/IDEA_REPORT.md` 已系统调研 DenseFormer/AttnRes/XAttnRes/Delta AttnRes/Hyper-Connections/MUDDFormer/DenseNet-RDNet/ConvGRU/FiLM 等并给出差异；`revision/DHF_VERSION_AUDIT.md` 记录视频流/时序调研 | 部分满足 | 尚需写入论文 Related Work 并形成差异对比表；旧稿宣称与最新工作边界未改 |
| R3-2 | DHF 关键超参缺失（Slice_mem 比例、buffer 更新、⊕、窗口、各 stage 层数/配置） | 代码事实已核对并文档化：memory_ratio=0.25（groups=4）、dense_stages={4,5}（6+3 blocks→5+2 fusion=7）、⊕为 DMA buffer 写入、无窗口、无 detach；`revision/DHF_VERSION_AUDIT.md`、`docs/AGENT_HANDOFF.md` §3 | 部分满足 | 需写入方法节与超参表；新 DHF 机制的对应细节未定稿 |
| R3-3 | DCCA 关键配置缺失（r_h/r_w 值与理由、C3/C4 是否同阈值、ChannelAttn 实现、α/β 初始化/优化） | 代码核对：C3/C4 均 (0.20,0.20)、ChannelAttn=SCSAPlug PCSA、α/β=学习标量初值 0.5；ratio sweep 已完成（r01/r02/r03，单 seed：0.2774 / 0.2856±0.0169 / 0.2957） | 部分满足 | 需写入正文/公式/图与敏感性表；多 seed 待补 |
| R3-4 | MAL 的 γ 取值、调参过程、敏感性实验缺失 | gamma 6 档 sweep 完成（见 R1-7 表；单 seed）；配置默认 γ=2.0 | 部分满足 | 需补多 seed、给出选择依据（当前无法支持 γ=2.0 最优）、写入正文与消融表 |
| R3-5 | 式(1)–(7) 变量与符号未定义 | 未做 | 未满足 | 需逐式补全变量定义与符号一致性检查 |
| R3-6 | Speed (%) 含义不清，疑似 FPS | 已定位应为 FPS；参数量已统计；FLOPs 有模型打印（待统一 512 输入） | 部分满足 | FPS 统一推理协议 benchmark 未做；论文表单位/协议未改 |
| R3-7 | 消融归因不可靠，缺单模块剥离/单模块实验；正文称三模块均有独立贡献 | 8 组合消融 + C1/C2 控制 + base/DCCA/full 3 seeds + gamma/ratio 实验已完成；结果表明 DHF 本身≈0、MAL≈0、DCCA AP50↑/AP75↓、full 相对 base +0.0196 AP | 部分满足 | 数据基本齐全，但结论与原稿相反；需补单 seed 行的多 seed、整合最终指标表并重写"独立贡献"表述（不能声称三模块均独立有效） |

---

## 四、总体总结

### 1. 已实质推进并在流程内完成的部分（A 级核心）

- **测试集独立/评估协议**（R1-2、R2-4、R1-10、R2-5 基础）：代码核查 + `tools/eval_unified.py` + `tools/eval_runs.py` + val/test 分离与一次性 test 评估机制；统一 val/test 评估正在跑（`outputs/eval_runs.log`，检查时 9/25 完成）。
- **数据审计与干净划分**（R1-3、R2-7 基础）：clean_split_v2、来源统计、md5/pHash 去重、按原图分组划分、manifest/审计报告已完成，跨子集重叠=0。
- **消融与控制实验**（R1-4、R2-9、R3-7 基础）：23 个主 run（含 base/DCCA/full 3 seeds、CoordAtt/DHF 控制、gamma/ratio 敏感性）+ r03 retry + 2 个 AttnRes pilot 全部完成，registry/runs 可追溯；统一 `eval_runs.py` 评估进行中。
- **DHF 版本审计与再设计调研**：确认 paper_v2 full 与旧最优模型同架构；证实旧 DHF 无 CoordAtt≈base（R2-9 审稿意见成立）；完成 AttnRes 修复 pilot（相对旧 DHF 明显改善，但相对 C0 仍无 AP 净收益）及全局 idea discovery 报告（12 候选筛选）。

### 2. 关键结论（必须反映到论文，不可沿用旧结论）

- **旧稿 57.3/60.4/60.5/60.6 指标不能再用**：旧划分存在严重泄漏，且旧产物混用 test+last.pth；新 clean_split_v2 下 base 0.2691±0.0026、DCCA 0.2856±0.0169、full 0.2887±0.0112（full vs base 3 seeds 全正 +0.0196，但绝对值低、增幅有限）。无 test 结论前按 val 记录；test 评估完成后再最终确定。
- **旧 DHF 方案不成立**：DHF 无 CoordAtt 0.2680≈base；CoordAtt-only 0.2986 最高 → 必须修改"DHF 独立有效"叙事；AttnRes 新 pilot 将 DHF 无 CoordAtt 提升至 0.2908（AP50 0.6416）但相对 C0（DCCA+MAL 0.2903）AP 仅持平、AP75 更低；full_attnres 0.2742 未优于老 full。
- **MAL γ=2.0 无最优性证据**：γ sweep 单 seed 非单调，γ=0.5 AP 0.2932 最好；需多 seed 或调整/收敛实验后下结论。
- **DCCA r=0.30 单 seed AP 0.2957 最高，但基线与种子噪声范围内**，需多 seed 验证。

### 3. 尚未满足要求的部分（按审稿意见统计，共 31 条）

- **满足**：3 条（R1-2、R2-4、R2-9 —— 方法/证据层面满足，稿件文字仍需同步修改）；
- **部分满足**：19 条（主要集中在已有数据但缺多 seed、成本指标、正文/公式/图/表更新）；
- **未满足**：9 条（R1-9、R1-11 仅定位、R1-12、R1-14、R2-1、R2-3、R2-6 仅定位、R2-10、R3-5，以及需改写的应用/排版/对比工作）。

### 4. 接下来按框架流程应做的事（不跳步）

1. 等 `tools/eval_runs.py` 完成：核对全部 `eval_val.json` 与训练日志一致、生成全部 `eval_test.json` 与 `revision/paper_v2_results.csv`；更新 `results_summary.md`、`EXPERIMENT_MATRIX.md`、`REVISION_PLAN.md`。
2. 补 A/B 级实验缺口：
   - 对需要下结论的行补多 seed（至少 DHF-only、MAL-only、组合/控制组或采用明确"单 seed 仅方向性"表述）；γ、DCCA ratio 若写入论文需多 seed；
   - 建立统一 512×512 的 Params/FLOPs/显存/FPS benchmark（B4/R1-8/R3-6）；
   - 基于 clean test 预测重做 FP 分析/困难负样本（R1-11）与尺寸分组表/图 7（R2-8）；
   - 尝试 R1-9/R2-3 火焰专用方法对比（可复现则同协议，不能则引用并说明差异）；
   - 若继续改进 DHF，按 `idea-stage/IDEA_REPORT.md` 推进 I1 Delta-AttnRes / I3 ConvGRU，并预注册多 seed 判读标准。
3. 文稿修订（C 级）：术语（DHF 非时序）、DCCA 公式(13)/参数/图 6、MAL 推导与 gamma、图 1/6/7/9、章节与表数值统一、引用 [25]/[27]/[31]、式(1)-(7) 变量、排版断词、应用表述收敛。
4. 回复信（R-1/R-2）：逐条给出"意见—动作—位置/证据"，数值只引用 `experiments/runs/<id>/eval_*.json` / `result.json`；在全部改动完成前不发返修稿。
5. 流程合规：所有新实验仅通过 `paper_v2/` 配置 + `experiments/queue*.yaml` + `pipeline/run_queue.py` 提交并进 registry；test 只在最终评估；旧配置/旧输出不修改；本地提交可追溯（远端 Forgejo 当前 DNS 不可解析/直连 IP 502，3+ commits 待恢复后推送）。

> 结论：**实验/评估核心链条已按返修流程推进约七成，但"满足审稿要求"还不能判定为完成** —— 31 条中仅 3 条在证据层面满足、19 条部分满足、9 条未满足；且新实验暴露的结论与原稿相反，下一阶段必须完成统一评估、补足多 seed/成本/对比/误检分析，并系统改写论文与回复信。

---

## 2026-12-25 更新（确认实验 + Phase C 初步产物）

- **B2/DCCA ratio (R1-6/R3-3)**：r=0.10/0.20/0.30 单/3-seed 已完成（r=0.30 val 0.2996±0.0073 / test 0.2777±0.0196；r=0.20 val 0.2856±0.0169 / test 0.2754±0.0126）；test 上两者接近，仍需在稿件中如实给出 val/test 与多 seed，不能只报 val；公式/图 6/正文仍未改（仍为部分满足）。
- **B3/MAL gamma (R1-7/R3-4)**：γ=0.5 vs 2.0 均已 3 seeds；val 上 γ=0.5 更高（0.2935±0.0023 vs 0.2799±0.0114），test 上 γ=2.0 略高（0.2639±0.0133 vs 0.2589±0.0122）；梯度推导与稿件口径统一仍待做（部分满足）。
- **B4/R1-8/R3-6 速度与复杂度**：`tools/benchmark_speed.py` + `revision/benchmark_speed_fp32.json`（及 fp16）完成统一 512×512/batch1/FP32+AMP/50 warmup+200 timed 协议（含 Params/FLOPs/显存/FPS 与协议元数据）；论文表/FPS 单位替换与权衡讨论待写（部分满足）。
- **B6/R1-11 误检分析**：`tools/analysis/clean_test_report.py` + `revision/clean_test_report.md/json` 完成在 clean test 预测上的显式阈值/匹配规则 FP 分解（背景/重复/定位）与 top FP 示例；困难负样本（车灯/强光/电弧/反射/蒸汽）人工分类示例仍待补（部分满足）。
- **B7/R2-8 尺寸分析**：GT 512×512 面积统计与 APs/APm/APl、ARs/ARm/ARl 已有（clean_test_report）；COCO 绝对面积 bucket small=8/medium=34/large=45，与旧稿“小目标主导”结论冲突，需按相对/绝对两种定义改写图 7 与小目标结论（部分满足）。
- **AttnRes 版 DHF**：3-seed val 0.2869±0.0092 / test 0.2519±0.0212，无稳定净收益；结构审计见 `revision/ATTNRES_DESIGN_AUDIT.md`。该方向暂不进入论文主贡献，优先完成既有评估/文稿修订。
- 状态更新后总体：满足 3、部分满足 19、未满足 9 未改变（实验数据/初步分析补强了 B2/B3/B4/B6/B7，但稿件级任务尚未完成）。
