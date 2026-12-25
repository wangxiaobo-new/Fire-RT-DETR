# AI2 暂停：以下仅为历史设计，勿训练或重新生成队列

改看 [AI2 修订交接](https://github.com/wangxiaobo-new/Fire-RT-DETR/blob/02782d9/AI2_RECALL.md)。A 已有对应重试结果，旧 PRF 未计负图。B/C/D/E/M 均暂停。

## [AI2-INDEPENDENT-REVIEW] C3 框监督区域反馈 / SCI 候选试验

来源：外部设计 v1 提出 C3 残差门控及 A–E；AI2 独立审阅、工程适配、M 对照和验证流程。基于 `experiment/validation-audit@1d9e272`，不依赖 DHF 分支。状态：算子检查及队列预演；未训练，效果未知。不要挂进现有队列自动执行。仅 SCI 主线验证，不为衍生稿另开训练。

## 1. 判断与先决条件

可实现，不等于值得训练。`experiments/runs/v2_{base,dcca_r03}_seed*/eval_val.json`（r03 的 seed0 用 retry）在 conf=0.73、IoU=0.5 下，基线 FP 23/17/12、FN 50/49/53；r03 FP 12/8/9、FN 44/41/50。这是全部验证图上的框计数，不是困难负图报警数。不能声称频域处理普遍加剧误报。74 图、98 实例、15 张空标注图；先固定并人工复核无火子集，区分真实火源、焊接定义、漏标、反光/照明、同一场景。不要按某个模型误检挑负样本。15 图即使全部可用，1 次图像报警变化也有 6.67 个百分点。

先查 C3 干预是否存在可挽回的误报和应保护的真阳性。不接受以注意力热图代替识别证据；不接 SAM、Query、额外头部预测任务或 DHF/MAL。若错误主要来自分辨率或标注，停止该路线。

## 2. 对照源码的计算图与理论边界

`HS3_HybridEncoder` 投影后按 C4(k=0)、C3(k=1)调用两个独立实例。`DctSpatialInteraction_fft_SMSA.fft` 实际是 `DctSpatialInteraction1`，并非 FFT。C4 不改，但 C3 变化仍会经 PAN 传至高层输出。512 输入、stride 8/16 → 64²/32²。均使用 r_h=r_w=0.30；分别抑制 19×19、9×9 左上矩形，不是删除30%的系数。0.30 为已有验证候选，不称最优。

逐样本逐通道，D_N[k,n]=sqrt((2−1[k=0])/N) cos(π(n+1/2)k/N)。F=D_H X D_Wᵀ，M=1−1[u<floor(Hr_h) 且 v<floor(Wr_w)]，Hf=D_Hᵀ(M⊙F)D_W。正交变换在 FP32 路径上计算。U 为 X⊙Hf 经过两次 3×3 卷积和 LeakyReLU(0.1)。R=αU+βT(U)，两标量初始均0.5，可学、无和为1的约束。T 仅调用 SCSAPlug._channel_self_attention：7×7 均池化、投影和组归一化、单头 Q/K/V，softmax(QKᵀ/√C)V 后投影及最近邻回采样。并非完整 SCSA 空间分支。乘法和非线性使 R 不再严格带限。

Z=W*X+b，1×1、零初始化；G=0.5+sigmoid(Z)。D: Y=X+G⊙R，初始 G=1；额外257参数，64²×256=1,048,576 投影 MAC，不含逐点运算和访存。实现保留原先两次加法顺序。对固定 X,R，D 偏离原输出的逐点范数 ≤0.5‖R‖；E 同一门作用全特征时 E−D=(G−1)X。若 R=0，D 不扰动 X，E 仍可改变 X。这是结构性质，不保证检测召回。D 的检测损失对 Z 的梯度为 σ′(Z)〈∂Ldet/∂Y,R〉，初始因子1/4；R 很弱时框监督仍可为门提供梯度，但也可能把框内背景抬高。非频率自适应、非分割真值、非首次引入注意力。

训练标签取增强后 normalized cxcywh，按与格子正面积相交取并集，外扩一格环带忽略。正负分别求 softplus(−Z)/softplus(Z) 均值，再平均非空项，权重0.1，仅主损失一次。单类、直接 Resize、无 MixUp。无框图默认不计辅助损失（原检测损失不变）；若确已复核，数据端可传标量布尔张量 region_verified_empty。padding/疑似漏标需数据端同步传 H×W 布尔 region_valid，当前加载器不自动生成，两字段不要用 Python bool 代替张量。未接入有效掩码前不得切换为 letterbox。推理不传 GT。记录 G 分位数、图内标准差、α/β、门梯度、门前后残差范数；这些需训练端采集，并非默认日志。

## 3. AI1 执行顺序（仓库根目录，独立干净工作树）

准备原有完整训练依赖及 DEIM-main/data/clean_split_v2。仅使用自己可信的 checkpoint。下列命令以 POSIX shell 为例，先设置 CKPT 为已完成 r03 seed0_retry 的最佳验证 EMA 文件路径。未设置则停止。不得用 test 或新挑选的权重替代。

```bash
python DEIM-main/tests/test_ai2_region.py
python DEIM-main/tests/test_ai2_region.py --integration
python pipeline/run_queue.py --queue experiments/queue_ai2_region.yaml --dry-run --no-prune
python tools/ai2_region_probe.py DEIM-main/configs/paper_v2/v2_dcca_r03_seed0.yml "${CKPT:?set trusted validation EMA path}" outputs/ai2_probe/s0.json
```

集成检查用随机模型检验只有门的 weight/bias 可缺、检测输出等价、梯度及损失计次；另用真实批次核对优化器包含门、无未用梯度异常、空框/小框/非方图、导出以及 EMA 回载。失败即暂停，不能放宽加载条件。探针使用原评估器，严格加载，固定 C4、FP32、EMA、val，C3 两残差同步乘1/0.5/0。先复核标注与权重哈希和 scale=1 计数，再换 seed1/2 对应配置、权重及输出名。可附 `--verified` 指向预先审核的困难负图整数 ID 数组文件，未指定时只描述空标注图。输出含本地图像 ID，勿直接提交。每图 FP 数差不代表同一个框消失，需回看候选框。若统一评估器缺依赖或类别映射不符，先排障，禁止静默改值。

**决策门**：比较固定0.73及达到90%召回的最高阈值（按得分降序同类 IoU≥0.5 一对一，含同分并列；r90=null 即不可达，不降目标）。按图配对看 TP 丢失/新增及 FP 计数。若没有已核验困难负图、或无可重复的残差相关误报，先回报证据不足，不排长训。若常数缩放已足够，优先廉价方案。缩放导致分布偏移，只作诊断。只有减弱残差既救回部分背景误报、又损害部分真火等支持空间区分的证据，才建议进入下步。

```bash
python pipeline/run_queue.py --queue experiments/queue_ai2_region.yaml --no-prune --only v2_ai2_region_a_seed0 v2_ai2_region_d_seed0
```

单卡串行，不并发覆盖其他训练。沿用 PResNet50、DFINETransformer、VFL、150 epochs、从头训练；统一关闭 AMP 和 scaler，使队列命令与配置一致。旧记录缺少 --use-amp，不能仅凭 YAML 断定其精度。队列从仓库根目录覆盖相对数据路径，核对 resolved 和实际路径。若需短训，另建 UID，不拿短训排序下结论。新权重各用对应配置重跑探针与 `tools/eval_unified.py --split val --split-root DEIM-main/data/clean_split_v2`（另传 -c 配置 -k 权重 -o 新输出路径）；检查同轮 EMA、非缺失键、训练日志与回载一致。

## 4. 控制组和停止条件

|后缀|输出和监督|对比的含义|
|---|---|---|
|a|X+R，无|新协议锚点|
|d|X+G·R，有|主假设|
|m|X+mean_hw(G)·R，有|同一头同监督，每图一个增益；D≈M 不支持空间布局必要性|
|b|X+R，有|D≈B 优先仅辅助，推理可移除头|
|c|X+G·R，无区域监督|D≈C 不主张框监督必要|
|e|G·(X+R)，有|D≈E 不主张残差位置更优|

只有 A/D 显示潜力才按相同 `--only` 接 M/B/C/E。用 `python DEIM-main/ai2_region_plan.py a d m b c e --seeds 1 2 --write` 生成确认配置，审查后在结果分支提交，按 `validation_run.py` 逐项同条件复测或扩展独立队列。切勿把同一个配置用两种入口重复启动。若主张频带特异性，再生成 `ap dp --seeds 0 1 2 --write`，仅 C3 全通，比较 (D−A)−(D′−A′)，全通输入约 X²，非普通卷积。按指标说明改善方向。无交互证据则只称区域残差门控。

建议预先锁定：同召回困难负图 FPPI（总误检框/核验图数）相对下降≥10%，同时报告计数、至少一次误报的图像比例；A 为0时不算相对值。原图面积<1024 px² 的小火 Recall@0.5 下降≤1个百分点，总 AP 下降≤0.3个百分点，同设备 batch1 同精度预热同步 p95 增幅≤5%，同时报 p50 和端到端成本。按独立场景配对 bootstrap，种子不算新场景；样本不足、区间宽、未达召回或证据互相矛盾均不宣称有效。不可换算每小时报警。测试集此前已有报告，不作为筛选或新的盲测。

## 5. 回传及论证检查

保留 `experiments/runs/<id>/{meta.json,config.resolved.yml,result.json,eval_val.json}` 格式，另附去标识 `region_summary.json`：commit、seed、配置/标注/权重指纹、实际精度、阈值、场景和样本数、FP/FN/TP、FPPI、small_n/Recall、AP/AP50/AP75/AR100、延迟、失败原因、继续或停止。先删绝对路径与逐图 ID，只推结果分支，不上传数据、权重、私有文稿或原始日志。AI2 下次按 A/D→M→B/C/E→可选频带交互复核，不把提案写成结果。

创新边界对应 R1.1/R2.2/R3.1：区分 [SCRDet](https://openaccess.thecvf.com/content_ICCV_2019/html/Yang_SCRDet_Towards_More_Robust_Detection_for_Small_Cluttered_and_Rotated_ICCV_2019_paper.html) 的监督注意、[SSA-CNN](https://arxiv.org/abs/1902.09080) 的框监督特征拼接和 [FreqFusion](https://arxiv.org/abs/2408.12879) 的自适应滤波；不借用跨任务增益。R1.6/R3.3：用第2节补逆式、格点、通道细节，灰度演示不作为模型证据。R1.4/R3.7：配对消融；R1.11/R2.8：核验误报及小目标分母；R1.8/R3.6：真实延迟而非参数替代。需在所有技术表述中区分原协议与新实现，不将新模块倒写为原始结果。
