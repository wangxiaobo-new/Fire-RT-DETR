#!/usr/bin/env python3
"""在本地使用仓库中模型对图像批量推理并把预测写入 FiftyOne，然后打开 App 进行人工校正。

用法示例：
  python scripts/fiftyone_auto_label_local.py \
    --config /home/wxb/mamba-main/DEIM-main/configs/deim_rtdetrv2/deim_r50vd_60e_coco_merged_waveletcon.yml \
    --resume /home/wxb/mamba-main/outputs/deim_rtdetrv2_PResNet_wavelet_120/best_stg2.pth \
    --images-dir /home/wxb/mamba-main/VMamba/imagedata/try_images_resized/test1 \
    --dataset-name auto_labeling_images \
    --label-field predictions0 \
    --max-samples 500

说明：脚本使用仓库中的 `engine.core.YAMLConfig` 载入模型定义并把 checkpoint 加载到模型中，
然后用一个小的 `FiftyOneModel` 封装器调用 `dataset.apply_model(...)` 写入预测字段。
"""
import argparse
import os
import sys
from pathlib import Path

import fiftyone as fo
import fiftyone.core.labels as fol
import fiftyone.types as fot
import torch
from PIL import Image
import torchvision.transforms as T

# 为了能导入仓库内部模块，确保把包含 `engine` 包的目录加入 sys.path
ROOT = Path(__file__).resolve().parents[1]
# `engine` 位于 DEIM-main/engine，因此优先把 DEIM-main 加入路径
DEIM_DIR = ROOT / "DEIM-main"
if DEIM_DIR.exists():
    sys.path.insert(0, str(DEIM_DIR))
else:
    # 兜底：把仓库根加入路径
    sys.path.insert(0, str(ROOT))

from engine.core import YAMLConfig
import fiftyone.core.models as fom


class FiftyOneModel(fom.Model):
    """Minimal FiftyOne model wrapper that calls the project's model+postprocessor."""
    def __init__(self, cfg, device=None, label_map=None, resize=640):
        super().__init__()
        self.cfg = cfg
        self.model = cfg.model.eval()
        self.postprocessor = cfg.postprocessor
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.model.to(self.device)
        try:
            self.postprocessor.to(self.device)
        except Exception:
            # some postprocessors may be pure python
            pass
        self.transform = T.Compose([T.ToTensor(), T.Resize((resize, resize))])
        self.resize = resize
        self.label_map = label_map or {}

    @property
    def media_type(self):
        return "image"

    def _convert_predictions(self, predictions, orig_w, orig_h):
        # predictions: list/dict with 'labels','boxes','scores'
        if isinstance(predictions, (list, tuple)):
            predictions = predictions[0]
        labels = predictions.get("labels")
        boxes = predictions.get("boxes")
        scores = predictions.get("scores")

        detections = []
        if boxes is None:
            return fol.Detections(detections=[])

        boxes = boxes.cpu()
        labels = labels.cpu()
        scores = scores.cpu()

        for lab, box, score in zip(labels, boxes, scores):
            x1, y1, x2, y2 = [float(v) for v in box]
            w = x2 - x1
            h = y2 - y1
            # normalize
            bbox_norm = [x1 / orig_w, y1 / orig_h, w / orig_w, h / orig_h]
            label_name = self.label_map.get(int(lab.item()), str(int(lab.item()))) if self.label_map else str(int(lab.item()))
            detections.append(fol.Detection(label=label_name, bounding_box=bbox_norm, confidence=float(score)))

        return fol.Detections(detections=detections)

    def predict(self, image):
        # image: numpy array (H,W,3)
        pil = Image.fromarray(image).convert("RGB")
        orig_w, orig_h = pil.size
        x = self.transform(pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.model(x)
            orig_sizes = torch.tensor([[orig_h, orig_w]], device=self.device)
            predictions = self.postprocessor(outputs, orig_sizes)
        return self._convert_predictions(predictions[0], orig_w, orig_h)

    def predict_all(self, images):
        results = []
        for img in images:
            results.append(self.predict(img))
        return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--resume", required=True)
    p.add_argument("--images-dir", required=True)
    p.add_argument("--dataset-name", default="auto_labeling_images")
    p.add_argument("--label-field", default="predictions0")
    p.add_argument("--max-samples", type=int, default=500)
    p.add_argument("--resize", type=int, default=512, help="模型输入短边/长边缩放为 resize x resize（像素）")
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--confidence-threshold", type=float, default=0.0)
    args = p.parse_args()

    # load dataset (image directory). 如果存在同名 FiftyOne 数据集则加载
    if args.dataset_name in fo.list_datasets():
        ds = fo.load_dataset(args.dataset_name)
    else:
        ds = fo.Dataset.from_dir(dataset_type=fot.ImageDirectory, dataset_dir=args.images_dir, name=args.dataset_name)

    # load config and checkpoint
    cfg = YAMLConfig(args.config, resume=args.resume)
    # load state dict
    checkpoint = torch.load(args.resume, map_location="cpu")
    if "ema" in checkpoint:
        state = checkpoint["ema"]["module"]
    elif "model" in checkpoint:
        state = checkpoint["model"]
    else:
        state = checkpoint
    try:
        cfg.model.load_state_dict(state)
    except Exception:
        # if state is full checkpoint, try matching
        cfg.model.load_state_dict(state, strict=False)

    # prepare label map if available in cfg.yaml_cfg
    label_map = {}
    try:
        if hasattr(cfg, "yaml_cfg") and cfg.yaml_cfg is not None:
            lm = cfg.yaml_cfg.get("label_map") or cfg.yaml_cfg.get("label_map_file")
            # if lm is dict use it, otherwise skip
            if isinstance(lm, dict):
                label_map = {int(k): v for k, v in lm.items()}
    except Exception:
        pass

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = FiftyOneModel(cfg, device=device, label_map=label_map, resize=args.resize)

    # choose subset for prediction
    view = ds.take(args.max_samples, seed=51)

    # apply model, writing predictions into label_field
    print(f"Applying model to {len(view)} samples, writing to field '{args.label_field}'...")
    view.apply_model(model, label_field=args.label_field)

    # optional: filter by confidence (if label_field has scores)
    if args.confidence_threshold > 0.0:
        from fiftyone import ViewField as F
        if view.has_sample_field(args.label_field):
            view = view.filter_labels(args.label_field, F("confidence") > args.confidence_threshold, only_matches=False)

    # launch FiftyOne App for interactive correction
    print("Launching FiftyOne App...")
    session = fo.launch_app(view, port=args.port)
    print("FiftyOne App launched. Close the App (Ctrl+C) to exit script.")


if __name__ == "__main__":
    main()
