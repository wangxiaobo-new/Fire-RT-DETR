# B6 误检/困难负样本人工核验记录（clean_split_v2 test）

> 日期：2026-12-29
> 依据：`revision/figures/negative_test_images.png` 目视核验（11 张 test 负样本图，0 标注图），
> 结合各模型 `pred_test.json` 与 `eval_test.json` 中 best-F1 阈值统计。
> 注意：类别为目视初判，正式投稿前建议作者二次核验；不得按模型误检挑选负样本。

## 1. test 负样本图目视分类（11 张）

| 文件名 | 目视内容/困难类型 | 备注 |
|---|---|---|
| `fire_0_34.jpg` | 建筑火灾/浓烟场景，画面明确有火与烟 | **旧 `annotations.json` 中为 `category_id=0, bbox=[0,62,0,0], empty_annotation=True` 占位标注；被 `prepare_annotations_for_training.py` 过滤后成为“负样本”**。该图存在标注/负样本定义问题：模型检出火反被计 FP，建议核实后从负样本统计中剔除或重新标注，并在论文中说明 |
| `img_not_fire020.png` | 室外人群/消防员与灭火器、路面红色物体 | 红色物体/人员干扰 |
| `img_not_fire032.png` | 海面日落/太阳反光 | 强光/反射 |
| `img_not_fire036.png` | 室内吊灯/强光灯具 | 强光/灯光 |
| `img_not_fire048.png` | 穿防护服人员手持手电 | 小光源/高亮反光 |
| `img_not_fire061.png` | 海面红色晚霞/逆光 | 强光/橙色照明 |
| `img_not_fire064.png` | 建筑上方大面积烟羽 | 烟雾/类烟物体 |
| `img_not_fire069.png` | 湖面日落倒影 | 反射/强光 |
| `img_not_fire075.png` | 红色消防栓+水带 | 红色物体/设备 |
| `img_not_fire082.png` | 消防员+车辆/车灯 | 车灯/车辆/人员 |
| `img_not_fire102.png` | 室外白色蒸汽/烟云 | 蒸汽/类烟物体 |

## 2. 各模型在负样本图上的误检（best-F1 阈值，all-images-v2）

| run | 阈值 | 产生 FP 的负样本图（预测数/最高分） |
|---|---:|---|
| `v2_full_seed0` | 0.520 | `fire_0_34.jpg` (1, 0.860); `img_not_fire082.png` (1, 0.806) |
| `v2_dcca_r03_seed2` | 0.550 | `fire_0_34.jpg` (1, 0.842); `img_not_fire036.png` (2, 0.742); `img_not_fire064.png` (1, 0.635); `img_not_fire069.png` (1, 0.662); `img_not_fire075.png` (1, 0.713); `img_not_fire082.png` (1, 0.675) |
| `v2_dcca_seed0` | 0.695 | `img_not_fire036.png` (1, 0.748); `img_not_fire075.png` (1, 0.755); `img_not_fire082.png` (1, 0.776) |
| `v2_dhf_attnres_nocoordatt_seed0` | 0.555 | `fire_0_34.jpg` (1, 0.771); `img_not_fire036.png` (1, 0.579); `img_not_fire064.png` (1, 0.606); `img_not_fire082.png` (1, 0.695) |

## 3. 结论与修订建议

1. **负样本集合含 1 张明显火灾图 `fire_0_34.jpg`**（旧占位空标注导致），这会在所有模型上制造不一致的 FP/FN；
   建议先核验/重标或从“verified negatives”统计中剔除，并报告剔除前后指标敏感性；不得默默删图。
2. 困难负样本类型与审稿人 1-11 列举一致：**强光/灯光（036/048/061/032/069）、反射（032/069）、类烟/蒸汽（064/102）、车灯/车辆/人员（082/020）、红色设备（075/020）**。
   其中 `img_not_fire064.png`（烟羽）与 `img_not_fire036.png`（吊灯）/`082`（车辆灯光）是多个模型共同误报源。
3. **15? 11 张负样本、样本太少**：单图变化即显著影响百分比（1/11≈9.1 pt）；旧稿“背景误报 58%、重复检测 26%”
   来自旧泄漏预测且无阈值定义，不能再用；新的 all-images-v2 统计与阈值/匹配规则见 `revision/clean_test_report.md/json`。
4. 后续报告应同时给出：positive-image FP/FN、负样本图 FP（FPPI 或每图报警率）、阈值定义、代表性示例图
   （`revision/figures/fp_examples_*.png`、`negative_test_images.png`）；跨场景泛化需要另建未见负样本集。
