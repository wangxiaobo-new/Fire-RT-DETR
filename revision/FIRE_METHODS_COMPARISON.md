# 火焰检测专用方法对比调研（B5 / R1-9 / R2-3）

> 日期：2026-12-26。快速网络检索结果，正式引用/比较前需核对原文与代码仓库。
> 当前论文协议：clean_split_v2（74 图/87 实例 test，单类 fire，FP32、pretrained=False、
> 512×512、150 epoch），评估为 val 选模 + test 一次性 COCO AP/AP50/AP75/AR50/AR100 +
> all-images-v2 P/R/F1 + `tools/benchmark_speed.py`（明确标注协议）。
> 与文献直接比较时必须声明数据/类别/输入分辨率/预训练/评价脚本差异，不能把不同数据集数字
> 当成同协议结果。

## 1. 候选方法与可得性

| 方法 | 论文/年份 | 代码/数据入口 | 方法要点 | 报告指标（原文，需核对） | 与本协议能否直接同协议复现 |
|---|---|---|---|---|---|
| **IFS-DETR** | Chen et al., *Measurement* 241 (2024), “IFS-DETR: A real-time industrial fire smoke detection algorithm based on an end-to-end structured network” | https://github.com/Sonnenb1ume/IFS-DETR | LeanNet 轻量深度可分离骨干 + AFFNet 对齐特征融合（EFCA 注意力）+ IoU-aware query selection + 长宽比 denoising + Inner-SIoU | 面向工业烟火（fire/smoke 两类），需读原文/仓库取 mAP；Jetson Orin Nano 实时 | 代码/数据在仓库（数据需外部网盘）；类别为 fire+smoke、数据集不同；若要同协议需将代码适配到 clean_split_v2 单类 fire，工作量中高 |
| **FTA-DETR** | Zheng et al., *Expert Systems with Applications* 248, 123394 (2024), “FTA-DETR: An efficient and precise fire detection framework based on an end-to-end architecture applicable to embedded platforms” | https://github.com/wanggoat/FTA-detr | Deformable-DETR + DDPM 扩散数据增强 + trainable encoder + 交替高低层特征更新 + WIoUv3 + TensorRT | 摘要片段：数据增强 +2.42% mAP；Mivia 98.32% accuracy、FireNet 99.21% accuracy、BoWFire ~94% precision；A100 211 FPS / Jetson Orin Nano 76 FPS | 含扩散数据增强与 TensorRT，和 clean_split_v2 协议差异大；代码可得，但原数据/类别/分辨率不同；同协议需重跑/适配，成本高 |
| **YOLOv9-CBM** | Geng et al., *IEEE Access* 13:19612–19623 (2025), DOI 10.1109/ACCESS.2025.3534782 | https://github.com/GengHan-123/yolov9-cbm.git | YOLOv9 + C3-SE（SE 注意力）+ BiFPN + MPDIoU；CBM-Fire 数据集（2,000 fire/smoke 图） | 检索摘要：mAP50 87.1%、P 87.2%、R 78.3%、mAP50-95 65.0%（CBM-Fire）；比 YOLOv9 baseline recall +7.6%、mAP +3.8% | 数据为 CBM-Fire、可能 fire/smoke 两类/不同划分；与 clean_split_v2 单类 fire 不同；同协议需重训适配 |

## 2. 2025–2026 其他近期火焰/RT-DETR 工作（用于相关工作更新，不作为直接数值对比）

- FIRE-UAVDet（Information Sciences 2026）：RT-DETR-R18 + SARBlock 弱火点 + CPCFPN 跨尺度对齐 + 显著性双向聚合；在 HRSID-FD/Yuxi/FLAME2-DT 报告 mAP50 95%/89.3%/79.8%（不同数据集）。
- PVFire-YOLO（Scientific Reports 2026）：YOLOv12s + PPA + GD + 四尺度 ASFF，光伏小目标火；mAP50 84.4%、mAP50-95 49.2%、79 FPS。
- SDS-YOLO（Case Studies in Thermal Eng. 2026）：隧道火灾 SPD-Conv + DySample + SEAM；mAP50 86.9%、112 FPS、4.1M 参数。
- CGDS-YOLO（Scientific Reports 2025）：YOLOv7 + CDP-ELAN + GD + SlimNeck + NWD；mAP 70.8%（fire/smoke），小目标 40.4%。
- MicroSight-DETR / FM-RTDETR / PF-DETR / QRT-DETR / SCAF-DETR / HAR-DETR（2025–2026）：RT-DETR 小目标改进，P2/SPDConv/Mamba/频域小波/HiLo/双向注意力融合等。

## 3. 公平对比方案（后续转投稿可采用）

1. **同协议复现（优先但成本高）**：从 IFS-DETR、FTA-DETR、YOLOv9-CBM 官方仓库获取代码，将数据接口改到 `clean_split_v2`（单类 fire、512×512、val/test 使用同一 manifest；禁用额外数据增强/扩散增强差异，或明确作为各自方法的一部分报告），在同一 RTX 5070、同 `eval_unified.py`（all-images-v2）和同 `benchmark_speed.py` 下评估。
   - 需先核对官方仓库的依赖、权重与数据集许可；如果无法下载数据或不支持单类重训，则不能声称“同协议复现”。
2. **仅引用原文数值（次选）**：表 3 明确分组列出“原论文数据集/指标”，脚注写明类别（fire vs fire+smoke）、图像数、输入分辨率、预训练策略、评估脚本和硬件不同；不与本文 clean_split_v2 结果作无说明的横向比较。避免审稿人质疑“不同协议直接比数字”。
3. **额外支持证据**：在本数据集上与通用检测器（YOLO 系列等，已有 `outputs/yolo_comparison` 但旧划分需按 clean_split_v2 重跑）以及现有火焰检测方法在“相同数据划分”下比较，至少报告 AP50/AP75/APs/APm/APl/参数/FPS。

## 4. 当前状态与结论

- 本机已有代码/数据环境下，**尚未在本协议下复现 IFS-DETR / FTA-DETR / YOLOv9-CBM**；上述为检索到的官方入口与报告指标（需核对原文）。
- 后续转投前需决定：是否投入 GPU 时间做同协议重训（每方法 150 epoch 约 3.5h + 适配时间，且需外部数据/权重），或仅做协议说明的引用对比；在此之前不要将不同数据集数字混入同一比较表。
