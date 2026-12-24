# DHF Idea Discovery Report

- **Direction**：针对改进 RT-DETR 火焰检测论文中的 Dense History Fusion（DHF / 跨残差块历史融合）做全局调研与新一轮 idea 发散
- **Date**：2026-12-21
- **Pipeline（本次执行范围）**：`idea-discovery` Phase 1（全局调研）→ Phase 2（8–12 个想法风暴 + 可行性/计算成本/快速新颖性筛选）；未运行 Phase 3 跨模型 novelty reviewer、Phase 4 外部 review、Phase 5 pilot。所有新颖性结论为**快速检索级别**，正式写入论文/实验前需按 `/novelty-check` 核对原文。
- **Skill 检查**：`/idea-discovery` 未安装到当前会话的 `.claude/skills/`（manifest 无此条目），但 ARIS 源仓库存在完整技能：
  `/home/wxb/aris_repo/skills/idea-discovery/SKILL.md`；本文件按该技能的“单一 canonical 报告 / output hygiene”约定写入 `idea-stage/IDEA_REPORT.md`，不复制多份重复文档。

---

## 1. 本地证据基线（为什么必须重新设计 DHF）

来源：`experiments/registry.csv`、`experiments/runs/v2_*/result.json`、`revision/DHF_VERSION_AUDIT.md`、`revision/DHF_REDESIGN.md`、`revision/FAILURE_DIAGNOSIS.md`。

### 1.1 clean_split_v2 协议下的最新结果（val best，2026-12-21 08:46）

- 数据：clean_split_v2（train 593 组/1611 图像，val 74 原图/98 实例含 15 负样本，test 74 原图/87 实例），`pretrained=False`，统一全参训练 + 显式 `freeze:`，150 epoch。
- 已完成 19/23 主队列 run，当前 `v2_mal_g25_seed0` 运行中；剩余 `mal_g30`、`dcca_r01`、`dcca_r03`，随后自动运行 2 个 AttnRes DHF pilot。

| 配置 | seed 数 | AP（均值±std 或单值） | AP50 | 关键观察 |
|---|---:|---|---|---|
| base | 3 (0/1/2) | **0.2691 ± 0.0026**（0.2672/0.2721/0.2681） | 0.5467/0.6035/0.5607 | 噪声底小但绝对指标低 |
| DCCA-only | 3 | 0.2856 ± 0.0171（0.2664/0.2921/0.2983） | 0.6190/0.6132/0.6137 | AP50 稳定提升，AP75/seed 方差大 |
| full（DHF+DCCA+MAL） | 3 | **0.2887 ± 0.0112**（0.2810/0.3016/0.2836） | 0.6267/0.6297/0.5994 | 相对 base +0.0196（约 +7.3%） |
| DHF-only（含内嵌 CoordAtt） | 1 | 0.2873 | 0.5907 | 相对 base +0.018 |
| **DHF 无 CoordAtt（C2）** | 1 | **0.2680** | 0.5716 | 与 base mean 0.2691 基本持平 |
| **CoordAtt-only（C1）** | 1 | **0.2986** | 0.6287 | 单 seed 最高 |
| DCCA+MAL（C0） | 1 | 0.2903 | 0.5915 | — |
| DHF+DCCA | 1 | 0.2891 | 0.6187 | — |
| DHF+MAL | 1 | 0.2765 | 0.6084 | — |
| MAL-only | 1 | 0.2696 | 0.5817 | 基本在噪声内 |
| MAL γ=0.5/1.0/1.5/2.0/2.5 | 各 1 | 0.2932/0.2598/0.2781/0.2696/running | 0.6431/0.5502/0.5813/0.5817 | γ=0.5 目前最好但单 seed |

### 1.2 已核对的 DHF 实现事实

- 旧实现 `Conv_Channel_HistoryFusion2`（`DEIM-main/engine/backbone/PResNet_dense.py`）：
  候选 `[current_mem, mem_0..mem_{i-1}]` 沿通道 concat → **GAP → LayerNorm → 通道 MLP(降维 r=8) → Sigmoid 静态通道门控** → `gate*feats + feats` → 1×1 Conv 降维 → ReLU；
- 只在 `dense_stages={4,5}`（C3/C4，stride 16/32）启用，共 7 个融合模块；
- `cat([out, fused_mem])` **额外增加 C_m 通道**（width→width+C_m，Stage4 256→320，Stage5 512→640；无 CoordAtt 时合计约 +1.17M 参数），并接 CoordAtt；
- 无固定时间窗口、无 detach、单图输入（**不是视频时序**）；
- `Conv_Channel_HistoryFusion2` 与旧最优模型 `Channel_memory_fuse3_MAL` 的 state_dict key/shape 完全一致（970 keys），不存在“误用死代码版本”；
- 旧固定 query 类中 Branch B（`dw_conv/pw_conv`）被注释，旧 checkpoint 与当前死代码不完全等价（历史漂移）。

**结论（实验与代码一致）**：旧 DHF 自身的贡献接近于 0，旧 DHF-only 的增益主要来自内嵌 CoordAtt 与额外通道容量；需要的是**真正 input-dependent、零初始化、无额外通道、参数轻量**的深度聚合机制。

### 1.3 已排队但尚无结果的 pilot

- 新实现 `AttnResHistoryFusion` + `dense_memory_mode: replace`（见 `revision/DHF_REDESIGN.md`）：
  每 block 一个可学习 query + 无参数 RMSNorm key + 逐像素 depth softmax + 零初始化 1×1 残差投影，初始精确恒等；replace 模式用融合 memory 替换原 C_m 切片，不再增加通道。
- 配置：`v2_dhf_attnres_nocoordatt_seed0.yml`（46,737,555 params，较 C0 +53,825）、`v2_full_attnres_seed0.yml`（46,854,579）；
- 队列：`experiments/queue_pilot_attnres.yaml`，由 tmux `attnres_pilot_queue` 在主队列结束后串行启动；**目前无训练结果**。

---

## 2. Literature Landscape（近期论文与机制）

> 检索时间 2026-12-21；以下为快速核对摘要/二手页面后的要点，正式引用前需读原文。

### 2.1 深度 / 跨层残差聚合（与 DHF 最直接相关）

1. **DenseFormer**（NeurIPS 2024，arXiv:2402.02622）
   - 每个 block 后做 Depth-Weighted Averaging（DWA）：对所有先前 block 输出按学习到的**静态标量系数**加权平均（类似 DenseNet 但只学权重、不 concat）。
   - 结果：48-block DenseFormer PPL 17.84–17.87 vs Transformer 18.61；48 层可打 90 层 Transformer。
   - 局限：**权重是 token-independent 的静态标量**；AttnRes 的 16 层消融中 DenseFormer val loss 1.767 vs PreNorm 1.766（几乎无增益）；只在早期从头训练时有效（中途插入 DWA 会退化）；推理 BPS 从 5.94 降到 4.65（1×1 DenseFormer），需要 dilation/period 稀疏化（12×1、4×5）降低开销；剪掉 >15% 小权重会显著掉 PPL。
   - 对本文启示：**静态通道/标量深度权重容易退化为容量或恒等**；必须 input-dependent；还要控制推理开销。

2. **Attention Residuals / Block AttnRes**（Kimi/Moonshot，2026，arXiv:2603.15031）
   - 残差流的“深度维 softmax 注意力”：每层一个可学习 pseudo-query `w_l`，key = 无参数 RMSNorm(先前层表示)，value = 原始表示，沿 depth 做 softmax 加权。
   - Block AttnRes：按 block 摘要聚合（约 8 blocks），O(N·d) 内存；在 Kimi Linear（48B total / 3B active，1.4T tokens）预训练中稳定提升，缓解 PreNorm dilution、输出幅值随深度增长和梯度分布不均。
   - 消融：content-dependent 深度选择有效；multi-head depth attention 反而差；学习到的模式有对角占优（局部性保留）。
   - 对本文启示：**逐 block query + RMSNorm key + softmax over depth + 零初始化**是可借鉴的最小充分设计；但 LLM 预训练 1.4T token 与本文 1611 张 from-scratch 条件差异大，不能直接假设有效。

3. **XAttnRes: Cross-Stage Attention Residuals for Medical Image Segmentation**（arXiv:2604.03297，2026）
   - 把 AttnRes 扩展到多尺度 encoder–decoder CNN（U-Net/EMCAD，4 数据集 3 模态）：维护**全局 feature history pool**（encoder+decoder stage 输出），每 stage 用 pseudo-query attention 聚合所有先前 stage；用 adaptive spatial pooling（Down/Up）+ 1×1 channel projection 处理跨分辨率差异。
   - 结果：可替代 skip connections 保持性能；不同内容关注不同深度（边界关注高分辨率 encoder 特征，均匀组织关注深层语义）。
   - **新颖性警告**：这是与“把 AttnRes 用到 CNN 视觉骨干”最接近的工作；但它是**跨 stage、分割、带跨分辨率对齐**，DHF 是**同一 stage 内跨残差块、目标检测、单尺度、replace memory**，需要明确差异化并在论文引用。

4. **Delta Attention Residuals**（arXiv:2605.18855，2026）
   - 指出标准 AttnRes 的缺陷：候选是**累积 hidden states，冗余度高**，深层出现 **routing collapse**：attention 权重低对比度、趋近均匀（max weight ≈0.2）；
   - 改为对 **delta（每个 sublayer 引入的变化 `v_i = h_{i+1} - h_i`）** 做 attention，分布对比度提高（max weight ≈0.6）；220M–7.6B 规模上比 residual/AttnRes 稳定提升 1.7–8.2% val ppl；支持 pretrained checkpoint 微调转换。
   - 对本文启示：**“历史候选去冗余”比换 attention 形式更重要**；这直接启发了 Idea I1（对 block 间增量做深度路由）。

5. **Hyper-Connections**（ICLR 2025，arXiv:2409.19606）与 **Stream Collapse**（CIKM 2026，arXiv:2606.03483）
   - HC：把单 residual stream 扩成 n 条并行 stream，用 pre/post/res 三组可学习映射做深度+宽度混合；动态版（DHC）由输入生成混合矩阵；**动态投影零初始化** + 静态部分近似残差恒等，初始等价 PreNorm 残差；小 scale（0.01）。
   - Stream Collapse（2606.03483）：n 条 stream 初始复制相同输入，训练后 read/write 信号和范数集中到单一 dominant stream，`H_res` 接近恒等，多流退化成单流；提出 **Learned Stream Scaling（LSS）**：在 expansion 处给每条 stream 一个近恒等的可学习对角缩放（`nd` 参数），打破对称性可显著缓解。
   - 对本文启示：如果引入多流/多候选机制，要注意**对称性与 collapse**；可用 LSS 式 per-stream 缩放或多样性正则。

6. **MUDDFormer**（ICML 2025，arXiv:2502.12170）
   - MUDD connections：**per hidden state、per sequence position、per decoupled stream（Q/K/V/residual）动态生成** dense connection 权重（GELU MLP，无 softmax，input-independent keys），是 “depth-wise multi-head attention” 思路；
   - 收益：405M–1.4B 规模，匹配 1.8–2.4× 计算；+0.23% 参数 / +0.4% 计算；V stream 受益最大；全连接最优，稀疏变体有精度代价；需要 PrePostDANorm 稳定深窄模型；实测训练速度 81–90% Transformer++，激活显存 +20–30%。
   - 对本文启示：**动态、多路（query/key/value/stream 解耦）**有效但开销大；对小数据检测应做轻量化（单 query、少量参数）并避免显存膨胀。

### 2.2 稠密连接与多尺度融合的局限

- **DenseNet / RDNet（DenseNets Reloaded, ECCV 2024, arXiv:2403.19588）**：concat 提升矩阵秩（`rank(X,f(X))=rank(X)+rank(f(X))` vs 加和上界），但 dense concat 显存约为 ResNet 的 ~3 倍、通道随深度线性增长、冗余增长；RDNet 用更宽更浅、每 3 块 stride-1 transition、growth rate 与输入维解耦，训练快 ~35%、显存少 ~18%，但 concat 内存仍高于 add。VoVNet OSA 用块末一次性聚合降低内存访问。ADNet 指出过度 dense connection 降低参数效率、过拟合，部分前层特征成为纯冗余。
- **FPN/PAN/BiFPN/ASFF 系动态融合**：BiFPN 是沿固定双向路径的学习标量权重，无 per-pixel/per-sample 自适应；ASFF 用 1×1 conv + softmax 生成空间权重但内存/延迟高；两者都可能把某些层权重压到 0（CFFC 指出）导致退化为单输入；2025–2026 出现 DMSF（per-sample/direction/level 标量权重但非 pixel-level）、AFGS（双路径+黄金分割混合）、PAS-YOLOv13（ASFF 注入）等，但都还在“sample-level 或高价 per-pixel”之间权衡。
- **针对检测骨干的跨层/辅助融合**：MHAF-YOLO（2502.04656，浅层辅助融合+深层辅助融合）、HierLight-YOLO（2509.22365，层次化扩展 PAN + dense residual skip）、CFMD（2504.01326，动态跨层融合，Mamba 上下文感知）、AGPF（2611.19836，多尺度记忆动态源选择）均在 neck/FPN 层做跨尺度融合，与“stage 内跨 block 的 depth 聚合”定位不同，但说明“动态历史读取”是活跃方向，必须避免审稿人认为与 FPN 工作重复。

### 2.3 记忆 / 递归 / 门控融合（跨任务可借鉴）

- **视频记忆读取**：STM（dense affinity 读取所有历史帧 key/value）、STCN（key/value 解耦、L2 匹配）、XMem（sensory→working→long-term 三层记忆，anisotropic L2、周期性巩固）、Cutie（object-level query + pixel memory）。共性：**按位置/内容的 key-value 读取 + 写入门控/冗余过滤 + 分层压缩**；LD/LLNL 2024 指出无条件每帧写入会把无关/场景切换混入，建议 affinity 写入分类器。见 `revision/DHF_VERSION_AUDIT.md` §4（含链接）。
- **ConvGRU / ConvLSTM 递归状态**：`h_t = (1-z_t)⊙h_{t-1} + z_t⊙tanh(W[x_t, r_t⊙h_{t-1}])`；比 ConvLSTM 轻；2025–2026 出现 Visibility-Gated ConvGRU（2026，用可见性图门控写回，避免遮挡污染记忆）、DeTracker（2601.09240，稳定卫星视频车辆检测，BiFPN 前后 ConvGRU 时序聚合）、AttentiveGRU（2504.00559，雷达 BEV per-query ConvGRU）；检索显示**没有**直接用于“单图 CNN 检测骨干的跨 block depth 递归记忆”的工作。
- **FiLM / gated residual fusion**：FiLM 型 `γ,β` 调制 + 零初始化残差在检测/多尺度融合中广泛存在（EnYOLO-World 的 FiLM-driven PAN、SAGE 2610.36719 的 Register-Token FiLM + Laplacian 高频增强 + 门控差分融合、AeroSem-YOLO 的 ZMRF 零初始化多尺度残差、DeSPAR PC-FiLM）；小数据 gated fusion 在 2026 基准中被认为比 concat/attention 更稳（仅 +~258 参数）。说明**零初始化/门控残差 + protected base branch**是小数据下的安全模式，但纯 FiLM 新颖性偏低。

### 2.4 火焰 / RT-DETR / 小目标检测背景

- 近期 RT-DETR 改进（2025–2026）：MicroSight-DETR（Sci Rep 2026，Mamba 骨干+频域融合+SPDConv neck，UAV 微目标）、FM-RTDETR（IEEE SPL 2025，特征聚合扩散网络+并行空洞 Mamba 融合）、PF-DETR（PLOS ONE 2026，P2 head+小波高频融合+HiLo attention）、QRT-DETR、MGE-DETR、SCAF-DETR、HAR-DETR 等，主题集中在 **P2 高分辨率头、SPDConv/OmniKernel 轻量卷积、Mamba/线性注意力骨干、频域（小波）融合、注意力门控双向 FPN、NWD/Inner-IoU 损失**。
- 火焰检测近期工作：FIRE-UAVDet（Information Sciences 2026，RT-DETR-R18 + SARBlock 弱火点 + CPCFPN 跨尺度对齐 + 显著性双向聚合，mAP50 95%/89.3%/79.8% 在不同数据集）、PVFire-YOLO（Sci Rep 2026，YOLOv12s + PPA + GD + 四尺度 ASFF，小目标 mAP50 84.4）、SDS-YOLO（隧道火灾，SPD-Conv+DySample+SEAM，86.9 mAP50，4.1M 参数）、CGDS-YOLO（YOLOv7+CDP-ELAN+GD+SlimNeck+NWD）、MNOPNet（旋转框 wildfire）、Lightweight RT-DETR+BiFPN（Opto-Electron Eng 2026，mAP50 0.845/0.791）等。
- 对 DHF 的启示：(a) 火焰小/弱目标在高 stride 层空间信息少，跨 block 融合必须有尺度/位置自适应，且不宜只在 stride 32 做“全局通道 SE”；(b) 频域高频/边缘线索是火焰任务常见先验，可作为 DHF 路由的轻量条件（但需区别于 cross-scale 频域 FPN）；(c) 文献普遍用预训练骨干与更大数据集，本文 clean_split + from-scratch 条件更苛刻，应报告多 seed 与参数量/FLOPs，不夸大绝对指标。

---

## 3. 未解决问题与反复出现的局限性（跨论文归纳）

| # | 反复出现的局限 | 证据/代表工作 | 对 DHF 的要求 |
|---|---|---|---|
| L1 | **静态深度/融合权重无效或退化** | DenseFormer 静态标量（AttnRes 消融≈无增益）；本文 `Conv_Channel_HistoryFusion2` 是 GAP→通道 SE 静态门控，无 CoordAtt 时 AP 0.2680≈base 0.2691 | 必须 **input-dependent（per-sample 或 per-pixel）** |
| L2 | **候选状态冗余 → routing collapse** | Delta AttnRes：AttnRes 累积 hidden states 冗余，深层权重趋均匀 max≈0.2；HC stream collapse 多流退化为单流 | 候选去冗余（delta/差分特征/RMSNorm/多样性正则） |
| L3 | **额外通道/参数容量混杂归因** | 本论文旧 DHF concat +1.17M 且内嵌 CoordAtt；DenseNet concat 内存/通道膨胀；MUDD +20–30% 激活内存 | 采用 **replace 同宽度、零初始化、参数匹配对照** |
| L4 | **跨尺度/跨分辨率异质性** | XAttnRes 需要 spatial alignment + channel projection；FPN/BiFPN/ASFF 已负责跨阶段融合 | DHF 保持在 stage 内同尺度（避免与 FPN 争夺职责与语义重复） |
| L5 | **小数据 from-scratch 过拟合/不稳定** | 本文最佳 epoch 常见 44–57 或 130–139；参数量/模块越复杂越易过拟合；gated fusion 在小数据更稳 | 参数量 ≤0.1M；恒等/小残差初始化；可加 dropout/正则；先单 seed pilot 后 3 seeds |
| L6 | **计算/内存/部署开销** | DenseFormer 推理 BPS 5.94→4.65；MUDDFormer 训练速度 81%；ASFF 延迟高；DenseNet 显存 ~3× | 融合在 bottleneck 内部、可用 1×1/深度可分离卷积，推理零额外分组/无全局 attention |
| L7 | **历史记忆污染/无条件写入** | XMem/LLNL 指出每帧无条件写入会把无关/切换帧混入；本文每 block 无条件写 mem_i | 可加 **write/relevance gate** 或 top-k 历史筛选 |
| L8 | **评价噪声与公平对照不足** | 本文 clean val 74 张/98 实例；seed 间 AP std：base 0.0026、DCCA 0.0171、full 0.0112；旧论文泄漏/混用产物 | 报告多 seed mean±std、参数/FLOPs/显存/FPS、CoordAtt/加宽对照；test 一次性评估 |
| L9 | **新 work 已抢占“AttnRes 视觉 CNN”** | XAttnRes（2604.03297）已做跨 stage 分割；Delta AttnRes（2605.18855）已指出累积状态冗余 | 差异化定位：**stage 内 runtime block 的 delta/门控记忆 + 检测**；引用并做对照 |

---

## 4. 想法风暴：12 个具体 DHF 候选（含已有 pilot）

> 计算成本基准（实测 paper_v2）：单 run 150 epoch ≈ 70–84 s/epoch ≈ **3.0–3.5 GPU 小时**；单卡 RTX 5070 12GB 必须串行；一个“nocoordatt + full”pair ≈ 6–7 h；3 seeds ≈ 18–21 h。参数量以 C0=`v2_dcca_mal`（46.68M）为基准。

### I1. Delta-AttnRes 深度路由（对 block 增量做逐像素 softmax）+ replace memory ★推荐
- **机制**：每 block 的候选值不用累积 `mem_t`，而用 block 间增量 `Δ_t = mem_t − mem_{t−1}`（或 `out_t − out_{t−1}`）；query `q_i` 与无参数 RMSNorm keys 点积 → 逐像素 depth softmax → 加权 delta → 零初始化 1×1 投影 residual 加回当前 memory；`dense_memory_mode: replace`（不增通道）。
- **假设**：解决 Delta AttnRes 指出的累积状态冗余与 routing collapse；保留恒等初始化，小数据稳定；参数量与 AttnRes 同量级（~54k）。
- **代码落点**：`PResNet_dense.py` 新增 `dense_fusion_mode='delta_attnres'`（复用已写 `AttnResHistoryFusion`，候选值改为 `torch.diff`/存 delta buffer）；配置 `paper_v2/` 新增 2 份；队列串行。
- **成本**：Δ参数量 ≈ +54k（无 CoordAtt 版本 46.74M vs C0 46.68M）；FLOPs 可忽略；pair 2 runs ≈ 6–7 h。
- **新颖性（快速检索）**：Delta AttnRes 仅在 LLM（220M–7.6B）验证；XAttnRes 是跨 stage 分割；**未检索到 stage 内 block-delta depth routing 用于单图 CNN 检测**。定位可写“把 delta-based depth attention 迁移到 CNN 检测 backbone，并与静态 SE history fusion 区分”。
- **风险**：delta 特征可能很弱/噪声大；需检查 attention 权重对比度（max weight/熵）与梯度范数；若 collapse 仍发生，见 I5。
- **筛选**：可行性 H，成本低，新颖性 中-高（相对当前工作）→ **优先 pilot**。

### I2. AttnRes 风格逐像素 depth attention + replace memory（已实现，已排队）★当前 pilot
- **机制**：`AttnResHistoryFusion`：候选 `[current_mem, mem_0..]` 上，每 block 可学习 query，RMSNorm key，逐像素 softmax over depth，value 原特征，`out = current_mem + proj_1x1(mix)`（`proj` 零初始化 → 初始化精确恒等）；`dense_memory_mode: replace` 用 fused 替换原 C_m 切片，保持 width 通道。
- **假设**：input-dependent 跨深度选择有效，且去掉额外通道容量混杂。
- **成本**：已实现；+53,825 params（nocoordatt 46,737,555）；2 个 run 已排队，主队列结束后自动执行（预计 ~7 h）。
- **新颖性**：中（XAttnRes 做跨 stage 分割，但 DHF 是 stage 内、检测、replace memory + 零初始化恒等；需在论文引用 XAttnRes 并说明差异）。
- **风险**：单 seed 噪声；需看 attention 是否 collapse（若 max weight 低/熵高 → I1/I5）。
- **筛选**：可行性 H（已做），成本低，新颖性 中 → **先看已排队结果**；结果正向则保留为 baseline dynamic 方案。

### I3. ConvGRU 式跨 block 递归记忆状态（depth-recurrent gate）★备用主 pilot
- **机制**：每个 stage 维护递归状态 `h_i`（宽度 C_m，replace memory）：
  `z_i = σ(Conv_{1×1}([mem_i, h_{i-1}]))`, `r_i = σ(Conv_{1×1}([mem_i,h_{i-1}]))`,
  `ĥ_i = tanh(Conv_{3×3 dw / 1×1}([mem_i, r_i⊙h_{i-1}]))`, `h_i = (1-z_i)⊙h_{i-1} + z_i⊙ĥ_i`；
  update gate bias 初始化为大负值（初始近似恒等/保留历史），或输出以 zero-init residual 注入当前 block。
- **假设**：用 ConvGRU 的输入相关递归更新替代“concat 全部历史 + 静态 SE”，参数量小、常数记忆、无需 softmax attention，避免 routing collapse；深度上 6 个 block 的梯度链短，可加 detach 选项控制长程。
- **代码落点**：新增 `dense_fusion_mode='convgru'`，`DenseMemoryBottleneck` 里将 `fusion(current_mem, history_list)` 改成带状态的递归更新（按 block 顺序传递 h）；可用 depthwise 3×3 或 1×1 控制参数 ~0.03–0.15M。
- **成本**：2 runs ≈ 6–7 h；参数 ~0.03–0.15M。
- **新颖性（快速检索）**：ConvGRU 主要用于视频/BEV 时序检测（Visibility-Gated ConvGRU 2026、DeTracker arXiv 2601.09240、AttentiveGRU 2504.00559）；**未发现用于单图检测 backbone 的 cross-block depth recurrence**；术语上可称“depth-recursive memory gate”，并引用视频 ConvGRU 作为机制来源。
- **风险**：递归相乘在 AMP 下需 fp32 gate；需 detach 消融防梯度爆炸；参数量要控制。
- **筛选**：可行性 H，成本低，新颖性 中 → **第二优先级 pilot**（与 I1 二选一或并行排队）。

### I4. 历史写入门控 + top-k 深度注意力（XMem / LLNL 式 relevance gate）
- **机制**：在 AttnRes/Delta-AttnRes 基础上，为每个历史 `mem_t` 引入可学习的 **write gate** `w_t = σ(α·cos(q_i, k_t) + b)`（或在 stage 内按 block 维护一个可学习标量写入概率），低相关历史不写入/被屏蔽；或每个像素只保留 top-k（k=2/3）历史候选；可选 `dense_history_detach=True`。
- **假设**：抑制无关/重复历史污染，减少小数据过拟合，提升 AP75/小目标；针对 L2/L7。
- **成本**：在 I1/I2 上增加 <5k 参数，无新增 run 成本（合并实现）；单独 pilot 2 runs ≈ 6–7 h。
- **新颖性**：中低（XMem 写入门控与 LLNL 批评是视频分割/检测已知；迁移到 CNN depth history 较新）；需避免与 I1/I2 同时改两个变量导致归因难——建议先跑 I1/I2，再在正向基础上加 I4 消融。
- **筛选**：可行性 H，成本低，新颖性 中低 → **增强项/后续消融**。

### I5. 深度注意力防塌缩正则：Learnable Stream Scaling + 熵/多样性惩罚
- **机制**：借鉴 HC Stream Collapse 的 LSS：对每个候选 memory stream 乘可学习近恒等缩放 `h_s`（初始化 0.9–1.0，或残差 scale 0.01），打破候选对称性；对深度 attention 权重加 **熵惩罚**（鼓励低熵/尖锐选择）或 block 间权重多样性惩罚，防止 max weight≈0.2 的均匀塌缩；零额外推理开销（缩放可合并进 1×1）。
- **假设**：若 I1/I2 出现权重均匀/所有 block 选同一候选，正则能恢复选择性；直接对应 Delta AttnRes 与 HC stream collapse 的诊断。
- **成本**：近零参数（LSS 每候选 1 标量），只需改 loss/模块；1–2 runs ≈ 3–7 h；需先加 diagnostics（记录 attention max weight/熵/候选权重均值）。
- **新颖性**：低-中（属于训练正则/诊断，不是主机制）；作为 I1/I2 的诊断工具与增强。
- **筛选**：可行性 H，成本低，新颖性 低-中 → **与 I1/I2 合并的诊断/备选**，不单独作为论文主贡献。

### I6. FiLM / 通道调制式历史融合（无 concat、无逐像素 attention）
- **机制**：把历史 memory 池化/均值成 `s_i`，用一个小 MLP 生成 `γ,β`（或 sigmoid gate），对当前 branch2b 输出做零初始化残差调制：`out = m_i + γ⊙m_i + β`（或 `m_i ⊙ σ(MLP([GAP(m_i), s_i]))`）；replace 到原 C_m 通道，不增加 width。
- **假设**：在极小参数/无额外通道下获得 input-dependent 的跨深度全局上下文；比静态 SE 更动态，但比逐像素 attention 更省/更稳。
- **成本**：~0.05–0.2M params；2 runs ≈ 6–7 h。
- **新颖性**：低-中（FiLM-driven PAN / gated residual 在检测 neck 常见：EnYOLO-World、SAGE、AeroSem ZMRF；但用于 backbone 内跨 block 历史调制的变体较少）。
- **筛选**：可行性 H，成本低，新颖性 低-中 → **低优先级备用**（若 I1/I3 因过拟合失败，FiLM 是更稳的 fallback）。

### I7. DenseFormer-lite 静态 DWA 深度加权（仅作对照/基线，不作为新方法）
- **机制**：每 block 对之前 block 输出按学习到的静态标量 `α_{i,j}` 加权（每 stage O(L²) 标量，~21 参数），恒等/last-block 初始化；不加 concat 通道。
- **假设/证据**：文献 AttnRes 消融显示静态 DWA 基本无增益；用作“静态 vs 动态”的对照，证明 I1/I2/I3 的 input-dependent 必要性。
- **成本**：参数几乎为 0；2 runs ≈ 6–7 h（可与任务矩阵中的 C2/C0 对照）。
- **新颖性**：低（DenseFormer 已发表；且已知效果弱）。
- **筛选**：可行性 H，成本低，新颖性 低 → **只作为 reviewer 期望的对照/消融**，不列入主贡献。

### I8. 多粒度记忆：最近 block 原始切片 + 旧 block 指数汇总（XMem 式 sensory/working/long-term）
- **机制**：维护最近 `r=1–2` 个 block 的原始 memory + 一个 EMA/压缩 summary `s_i = λ s_{i-1} + (1-λ) mem_i`（λ 可学习或固定 0.5），注意力只在 `[current, recent, summary]` 上（3–4 个 token）；跨 stage 可选传递 summary。
- **假设**：减少历史候选数量与冗余、抑制无关旧块，同时保留长程上下文；适合未来把 DHF 扩展到更多层/跨 stage。
- **成本**：~0.05M；2 runs ≈ 6–7 h；若跨 stage 需要与 FPN 协同解释，复杂度上升。
- **新颖性**：中（XMem 视频记忆分层，CNN depth 版本少）；但 stage 内仅 6 个 block，收益可能有限。
- **筛选**：可行性 M，成本中，新颖性 中 → **第二波/低优先级**。

### I9. 频域/边缘感知的深度路由（Flame-aware DHF）
- **机制**：用极轻的高频响应图（depthwise 3×3 Laplacian/差分或 1×1 可学习高通，避免完整 DCT 开销）作为 depth attention logits 的偏置或 write gate：火焰边缘/纹理区域更依赖保留细节的浅层/中间 block 历史记忆；`logit_t(p) = <q, RMSNorm(k_t(p))>/√C + λ·HF(p)·r_t`。
- **假设**：火焰小目标/边缘在有 DCCA 高频支路的基础上，DHF 也能按高频位置选择历史特征，提升 APs/AP75；与 DCCA 形成互补而非重复。
- **成本**：+<10k params；2 runs ≈ 6–7 h。
- **新颖性**：中（频域融合在 RT-DETR 已有 PF-DETR/QRT-DETR/MicroSight，但“深度历史路由的频域条件”检索未见；需与 DCCA 频域通道注意力明确区分：DCCA 在 FPN 侧做特征增强，这里在 backbone depth 维做路由）。
- **筛选**：可行性 M，成本低-中，新颖性 中-高（任务特异性）→ **第二波候选**，建议在 I1/I3 有正向信号后再加，避免一次改两个因素。

### I10. 通道分组/多 query 深度注意力（grouped depth attention）
- **机制**：把 C_m 通道分为 G 组（如 4），每组一个可学习 query 或每 group 独立 softmax；相比 per-pixel 全通道 query 更少参数/更平滑，避免过拟合；或 per-channel scalar gate（介于静态 SE 与 per-pixel 之间）。
- **假设**：AttnRes 多 head 在 LLM 负结果，但 CNN 通道组语义结构不同；分组可降低方差并保留通道选择。
- **成本**：~10–50k params；2 runs ≈ 6–7 h。
- **新颖性**：低-中（multi-head depth attention 在 AttnRes 消融中较差；channel-group 变体常见）。
- **筛选**：可行性 H，成本低，新颖性 低-中 → **I1/I2 的消融变体**，不优先。

### I11. 训练期随机历史 Dropout / block-drop 正则
- **机制**：训练时以概率 p 随机丢弃某些历史 `mem_t` 或整个 fusion 残差（类似 DropPath/Stochastic Depth），推理时保留全部或用期望缩放；可加在 I1/I2/I3 上，缓解小数据过拟合和候选共适应。
- **假设**：小数据（1611 图）下降低过拟合、提高 seed 稳定性；推理零开销。
- **成本**：0 参数；只需修改训练 forward；可作为 I1/I3 额外消融（+1 run）。
- **新颖性**：低（通用正则技巧）。
- **筛选**：可行性 H，成本极低，新颖性 低 → **过拟合缓解备选**，若 I1/I3 训练/val gap 大再加。

### I12. 参数匹配的加宽/零历史对照（审稿人公平性控制，不是新方法）
- **机制**：构造与 DHF 参数/FLOPs 匹配的普通 Bottleneck 加宽（branch2b/2c width 增加 C_m，无 history 融合），以及 `fused_mem=0`/随机噪声 memory 对照；配合已有 C0/C1/C2/C3，回答“收益是否只是容量/CoordAtt/随机扰动”。
- **成本**：2–3 runs ≈ 7–10 h（可对 seed0）。
- **新颖性**：无（对照实验），但 **R1-4/R2-9/R3-7 审稿意见必需**。当前已有 CoordAtt 控制组，但缺“同参数量加宽”对照；建议在 I1/I3 正向时一并补。
- **筛选**：必须做控制，优先级中（低于主 pilot，高于低价值变体）。

---

## 5. 筛选矩阵（可行性 / 计算成本 / 快速新颖性）

评分：可行性 H/M/L；成本按 pair 2 runs ≈ 6–7 h（单卡串行）；新颖性为快速检索级别。

| 排名 | 想法 | 可行性 | 计算成本（Δ参数；GPU 时） | 快速新颖性（最接近工作） | 主要风险 | 筛选结论 |
|---:|---|---|---|---|---|---|
| 1 | **I1 Delta-AttnRes depth routing** | H | +~54k；~7 h | 中-高（Delta AttnRes 仅 LLM；XAttnRes 跨 stage 分割） | 小数据下 delta 噪声；需 diagnose collapse | **首选新 pilot**（待 I2 结果后/并行排队） |
| 2 | **I3 ConvGRU depth memory** | H | +~30–150k；~7 h | 中（视频/BEV ConvGRU 已知；单图 depth recurrence 未检索到） | 递归梯度/AMP 精度；需 detach 选项 | **第二优先 pilot** |
| 3 | **I2 AttnRes+replace（已排队）** | H（已实现） | +54k；~7 h（运行中/排队） | 中（XAttnRes 2604.03297 最近） | 单 seed；collapse | **先看已排队结果**，作为动态基线 |
| 4 | I4 write gate + top-k | H | +<5k；附加/可合并 | 中低（XMem/LLNL 概念已知） | 与 I1/I2 叠加归因难 | 增强项：I1/I2 正向后再加 |
| 5 | I5 LSS/熵正则（含 attention 诊断） | H | ~0；~0–3 h | 低中（HC stream collapse/LSS 已知） | 需观测到 collapse 才有意义 | 诊断 + 增强，不单独立项 |
| 6 | I9 频域/边缘感知路由 | M | +<10k；~7 h | 中-高任务特异（DCCA/PF-DETR 频域 FPN 需区分） | 小数据过拟合；与 DCCA 交互 | 第二波候选（I1/I3 正向后再做） |
| 7 | I6 FiLM 历史调制（无 concat） | H | +50–200k；~7 h | 低中（EnYOLO-World/SAGE FiLM PAN） | 新颖性偏弱、可能仅小增益 | 低优先备用 |
| 8 | I8 多粒度 memory（recent+EMA） | M | +~50k；~7 h | 中（XMem 分层记忆） | stage 内仅 6 block、收益有限 | 低优先/扩展预备 |
| 9 | I12 同参数量加宽/零历史对照 | H | 匹配 ~1.17M；~7–10 h | 无（控制实验） | 必须与主 pilot 同协议 | **必须控制**（审稿归因） |
| 10 | I10 channel-group depth attention | H | +10–50k；~7 h | 低（AttnRes multi-head 消融偏负） | 增益不稳 | 变体消融，不优先 |
| 11 | I11 stochastic history dropout | H | 0；+1 run | 低（DropPath 类通用正则） | 需过拟合证据 | 过拟合时加做 |
| 12 | I7 DWA 静态深度加权 | H | ~0（标量）；~7 h | 低（DenseFormer 已发表；静态≈无增益） | 可能无提升 | 仅作静态/动态对照 |

### 5.1 硬性淘汰 / 不做

- **跨 stage 全局 history pool（XAttnRes 直接复刻）**：已有 2604.03297 在分割上做了，且与 FPN/PAN 跨阶段职责重复；除非明确做“检测版 XAttnRes 对比”，否则不优先。
- **完整 DCT/FFT 频域 history fusion**：DCCA 已负责频域；计算成本与新颖性都不划算（I9 仅用轻量高通条件而非完整 DCT）。
- **纯静态 SE / DWA 作为主要贡献**：文献与本地实验均显示静态门控≈无效。
- **把 DHF 表述为时序/视频帧建模**：单图输入，审稿人已质疑；统一为跨残差块/跨深度。

### 5.2 首选 pilot 顺序（单卡串行）

1. **等待并读取已排队 I2**（`v2_dhf_attnres_nocoordatt_seed0`、`v2_full_attnres_seed0`；主队列 3 个 pending 完成后自动启动）：
   - 判定标准：相对 C0 / C2 的 val AP/AP50/AP75，seed 噪声（当前 base std≈0.003，full std≈0.011）以及 attention 权重统计（max weight/熵/各候选均值）。
2. **I1 Delta-AttnRes pilot**（2 个配置：nocoordatt + full；复用 AttnRes 代码改为 delta candidates，replace 模式）：若 λ 有效，补 seed1/2；若 collapse/无效，按 `revision/FAILURE_DIAGNOSIS.md` 触发诊断。
3. **I3 ConvGRU pilot**（2 配置）：与 I1 并行逻辑但串行 GPU；重点测参数量/耗时与 detach 选项。
4. **I12 控制组**（同参数量加宽 + zero-memory control）：所有新 pilot 正向时必须补，用于回应审稿人 2-9/3-7 归因质疑。
5. 若 I1/I3 均无效：按顺序尝试 I9（频域条件路由）→ I6（FiLM fallback）→ I5 诊断/正则；同时复核预训练/训练配方问题（见 `revision/FAILURE_DIAGNOSIS.md` §1/§2，不单独在本报告展开）。

所有新配置必须放在 `DEIM-main/configs/paper_v2/`（只增不改）、显式 `freeze:`、通过 `experiments/queue.yaml` 或新 pilot queue + `pipeline/run_queue.py` 提交并自动登记 `experiments/registry.csv`；不得改动旧配置/旧输出；验证只在 val 选模，test 最终一次性评估。

---

## 6. 对当前论文/审稿的直接影响（简短）

- 旧 DHF 在 clean_split_v2 下本身几乎无贡献（C2≈base），主要收益来自 CoordAtt；因此仅靠现有 data 重跑不能支持“DHF 独立有效”的旧表述。
- I1/I2/I3 任一若能在多 seed 下稳定超过 C0/C2（且参数/FLOPs 相当、通过 I12 控制），才足以支撑“有效的跨深度历史融合”新贡献；若均失败，应按 `FAILURE_DIAGNOSIS.md` 调整论文故事（把 DHF 降级为探索/负结果，或以 DCCA/MAL 及协议修正为主线）。
- 论文中必须引用并区分：DenseFormer、Attention Residuals、XAttnRes、Delta Attention Residuals、DenseNet/RDNet、Hyper-Connections/Stream Collapse、MUDDFormer 以及视频记忆/ConvGRU 工作。

---

## 7. Sources / 参考链接（本次快速检索）

本地文件：
- `revision/DHF_VERSION_AUDIT.md`
- `revision/DHF_REDESIGN.md`
- `revision/FAILURE_DIAGNOSIS.md`
- `revision/EXPERIMENT_MATRIX.md`
- `experiments/registry.csv`、`experiments/runs/v2_*/result.json`

近期论文/网页（正式引用前请核对原文）：
- DenseFormer (NeurIPS 2024): https://arxiv.org/abs/2402.02622
- Attention Residuals (2026): https://arxiv.org/abs/2603.15031
- XAttnRes (2026): https://arxiv.org/abs/2604.03297
- Delta Attention Residuals (2026): https://arxiv.org/abs/2605.18855
- Hyper-Connections (ICLR 2025): https://arxiv.org/abs/2409.19606
- Analyzing Stream Collapse in Hyper-Connections (CIKM 2026): https://arxiv.org/abs/2606.03483
- MUDDFormer (ICML 2025): https://arxiv.org/abs/2502.12170
- DenseNets Reloaded / RDNet (ECCV 2024): https://arxiv.org/abs/2403.19588
- MHAF-YOLO (2025): https://arxiv.org/abs/2502.04656
- CFMD (2025): https://arxiv.org/abs/2504.01326
- HierLight-YOLO (2025): https://arxiv.org/abs/2509.22365
- AGPF (2026): https://arxiv.org/abs/2611.19836
- PAS-YOLOv13 (IET Image Processing): https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/ipr2.70469
- Visibility-Gated ConvGRU (2026): https://www.scitepress.org/Papers/2026/144227/144227.pdf
- DeTracker (2026): https://arxiv.org/html/2601.09240v2
- AttentiveGRU (2025): https://arxiv.org/html/2504.00559v1
- EnYOLO-World (FiLM-driven PAN): https://elcvia.cvc.uab.cat/article/download/2441/676/9816
- SAGE (2026): https://arxiv.org/html/2610.36719v1
- AeroSem-YOLO (PLOS ONE): https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0363545
- MicroSight-DETR (Sci Rep 2026): https://www.nature.com/articles/s41598-026-60439-4
- FM-RTDETR (IEEE SPL 2025): https://xplorestaging.ieee.org/document/10935299
- PF-DETR (PLOS ONE 2026): https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0352244
- FIRE-UAVDet (Information Sciences 2026): https://www.sciencedirect.com/science/article/abs/pii/S0020025526011199
- PVFire-YOLO (Sci Rep 2026): https://www.nature.com/articles/s41598-026-74289-7_reference.pdf
- MNOPNet (IEEE 2025/26): https://ieeexplore.ieee.org/document/11720171
- 视频记忆/时序融合调研汇总见 `revision/DHF_VERSION_AUDIT.md` §4（STM/STCN/XMem/Cutie 等）
