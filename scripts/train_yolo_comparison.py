"""
火焰检测对比模型训练：YOLO26m + YOLOv11m (从零训练，无预训练权重)
数据集: 1696 train / 212 val (与论文 DEIM 配置完全一致)
统一配置: 512×512, 150 epochs, 无水平翻转, 无mixup, mosaic开启

论文模型: RT-DETR + DHF + DCCA + MAL (~48M, pretrained=False)
对比模型: YOLO26m + YOLOv11m (均从头训练, 公平对比)
"""

import os, json
from ultralytics import YOLO

# ============================================================
# 配置
# ============================================================
DATA_YAML   = '/home/wxb/mamba-main/datasets/flame_yolo/dataset.yaml'
OUTPUT_DIR  = '/home/wxb/mamba-main/outputs/yolo_comparison'

COMMON_ARGS = dict(
    data=DATA_YAML,
    imgsz=512,          # 与论文一致
    epochs=150,         # 与论文一致
    batch=16,
    device=0,
    workers=0,
    amp=False,          # 关闭AMP避免网络下载检查卡死 (论文 use_amp: True)
    cos_lr=True,        # 与论文 flatcosine 一致
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3,
    hsv_h=0.015,        # 与论文 RandomPhotometricDistort(p=0.1) 类似
    hsv_s=0.7,
    hsv_v=0.4,
    fliplr=0.0,         # 关闭 — 论文中 RandomHorizontalFlip 被注释掉
    mosaic=1.0,         # 开启 — 论文 Mosaic 策略为 stop_epoch
    mixup=0.0,          # 关闭 — 论文 mixup_prob: 0.0
    pretrained=False,   # 从零训练 — 与论文 pretrained: False 一致
    save=True,
    save_period=15,     # 与论文 checkpoint_freq: 15 一致
    val=True,
    exist_ok=True,
    seed=42,
    verbose=True,
)

MODELS = [
    {
        'name': 'yolo26m_scratch',
        'model': 'yolo26m.yaml',   # 本地YAML,无需下载
        'desc': 'YOLO26-Medium (~22M, 75GFLOPs) — 从零训练，训练速度3x提升',
    },
    {
        'name': 'yolo11m_scratch',
        'model': 'yolo11m.yaml',   # 本地YAML,无需下载
        'desc': 'YOLOv11-Medium (~20M, 68GFLOPs) — 从零训练',
    },
]

# ============================================================
# 训练
# ============================================================
def train_model(cfg):
    print(f"\n{'='*60}")
    print(f"Training: {cfg['desc']}")
    print(f"Model: {cfg['model']} | From Scratch | 512x512 | 150 epochs")
    print(f"{'='*60}")
    model = YOLO(cfg['model'], task='detect')  # 从YAML构建，无预训练
    results = model.train(**COMMON_ARGS, name=cfg['name'], project=OUTPUT_DIR)
    rd = results.results_dict
    m = {
        'model': cfg['name'], 'desc': cfg['desc'],
        'mAP50-95': float(rd.get('metrics/mAP50-95(B)', 0)),
        'mAP50':    float(rd.get('metrics/mAP50(B)', 0)),
        'mAP75':    float(rd.get('metrics/mAP75(B)', 0)),
        'precision': float(rd.get('metrics/precision(B)', 0)),
        'recall':    float(rd.get('metrics/recall(B)', 0)),
    }
    print(f"\n{cfg['name']} done: mAP50-95={m['mAP50-95']:.4f}, mAP50={m['mAP50']:.4f}")
    return m

if __name__ == '__main__':
    print("="*80)
    print("火焰检测对比训练: YOLO26m + YOLOv11m (从零训练)")
    print(f"Data: {DATA_YAML} | Train=1696 Val=212 | 512x512 150ep")
    print("="*80)
    all_results = []
    for cfg in MODELS:
        try:
            all_results.append(train_model(cfg))
        except Exception as e:
            print(f"ERROR {cfg['name']}: {e}")
            import traceback; traceback.print_exc()

    print("\n" + "="*100)
    print(f"{'Model':<25} {'Params':<10} {'mAP@[.5:.95]':<15} {'mAP@.5':<12} {'mAP@.75':<12}")
    print("-"*100)
    for r in all_results:
        print(f"{r['model']:<25} {'~57M':<10} {r['mAP50-95']:<15.4f} {r['mAP50']:<12.4f} {r['mAP75']:<12.4f}")
    print("-"*100)
    print(f"{'RT-DETR (baseline)':<25} {'42.7M':<10} {'0.5313':<15} {'0.8550':<12} {'0.5694':<12}")
    print(f"{'RT-DETR+DHF+DCCA+MAL':<25} {'48.0M':<10} {'0.5755':<15} {'0.8846':<12} {'0.6110':<12}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(f'{OUTPUT_DIR}/summary.json', 'w') as f:
        json.dump({'yolo': all_results, 'paper_baseline': {'mAP50-95': 0.5313, 'mAP50': 0.8550}, 'paper_best': {'mAP50-95': 0.5755, 'mAP50': 0.8846}}, f, indent=2)
    print(f"\nSaved to {OUTPUT_DIR}/summary.json")
