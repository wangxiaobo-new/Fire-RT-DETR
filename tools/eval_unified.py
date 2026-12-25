#!/usr/bin/env python3
"""Unified detector evaluation with explicit, auditable metric definitions.

Purpose (revision items A1 / A3 / B7):
  * Evaluate one checkpoint on exactly one split (``val`` or ``test``).
  * Keep validation (model selection) and test (final one-shot evaluation) separate.
  * Emit standard COCO metrics plus explicit precision/recall/F1 at a fixed
    confidence threshold, and explicitly defined ``AR50``.
  * Record every piece of metadata needed to reproduce the number
    (checkpoint/training-epoch, split, annotation hash, thresholds, matching rule).

Definitions
-----------
* ``AP``, ``AP50``, ``AP75``, ``APs``, ``APm``, ``APl``, ``AR1``, ``AR10``,
  ``AR100``, ``ARs``, ``ARm``, ``ARl``:
  standard pycocotools ``COCOeval`` bbox statistics (maxDets=100, 101-point
  interpolated AP, areas defined by COCO: small < 32^2, medium < 96^2, large >= 96^2
  in original image pixels).
* ``AR50``: COCO Average Recall at a single IoU threshold of 0.50,
  ``maxDets=100``, computed by running ``COCOeval`` with ``iouThrs=[0.5]`` and taking
  the maxDets=100 recall entry (stats[8]).  It is *not* the 12-stat ``AR100`` and is
  always <= 1; it is expected to be >= AP50 on the same predictions because AP50 is
  the precision-recall integral at IoU 0.50 while AR50 is the maximum recall.
* ``Precision`` / ``Recall`` / ``F1`` at a confidence threshold: per-image greedy
  matching of predictions with ``score >= conf_thr`` (descending score) to unmatched
  ground-truth boxes with highest IoU; a match is TP when ``IoU >= iou_thr`` (default
  0.5), otherwise FP.  FN = number of unmatched GT boxes.  Predictions are restricted
  to ``category_id`` matching GT (single class here).  The exact threshold, IoU
  threshold and rule are written into the output JSON.

Usage:
  python3 tools/eval_unified.py \
      --config DEIM-main/configs/paper_v2/v2_full_seed0.yml \
      --checkpoint outputs/paper_v2/v2_full_seed0/best_val.pth \
      --split test --output experiments/runs/v2_full_seed0/eval_test.json \
      --save-predictions experiments/runs/v2_full_seed0/pred_test.json
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "DEIM-main") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "DEIM-main"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.core import YAMLConfig  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def remove_module_prefix(state: dict) -> dict:
    return {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}


def load_checkpoint_state(ckpt_path: Path, weights: str = "ema") -> Tuple[dict, dict]:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    info = {
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "checkpoint_keys": sorted(list(ck.keys())) if isinstance(ck, dict) else [],
    }
    if isinstance(ck, dict):
        info["checkpoint_last_epoch"] = ck.get("last_epoch")
        info["checkpoint_date"] = ck.get("date")
        if weights == "ema" and isinstance(ck.get("ema"), dict) and "module" in ck["ema"]:
            state = ck["ema"]["module"]
            info["weights_source"] = "ema.module"
        elif "model" in ck:
            state = ck["model"]
            info["weights_source"] = "model"
        else:
            state = ck
            info["weights_source"] = "raw_state_dict"
    else:
        state = ck
        info["weights_source"] = "raw"
    return remove_module_prefix(state), info


def build_model_and_loader(cfg_path: str, img_dir: Path, ann_file: Path, device: torch.device,
                           use_amp: bool):
    cfg = YAMLConfig(cfg_path, resume=None)
    # Never download/load extra pretrained weights during evaluation.
    for key in ("PResNet", "PResNet_dense", "HGNetv2"):
        if key in cfg.yaml_cfg and isinstance(cfg.yaml_cfg[key], dict):
            cfg.yaml_cfg[key]["pretrained"] = False
    cfg.yaml_cfg["val_dataloader"]["dataset"]["img_folder"] = str(img_dir)
    cfg.yaml_cfg["val_dataloader"]["dataset"]["ann_file"] = str(ann_file)
    model = cfg.model.to(device)
    model.eval()
    postprocessor = cfg.postprocessor
    data_loader = cfg.val_dataloader
    return cfg, model, postprocessor, data_loader


@torch.no_grad()
def generate_predictions(model, postprocessor, data_loader, device, use_amp: bool) -> List[dict]:
    preds: List[dict] = []
    n_images = 0
    amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    for samples, targets in data_loader:
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        if use_amp and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                outputs = model(samples)
        else:
            outputs = model(samples)
        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results = postprocessor(outputs, orig_target_sizes)
        for target, result in zip(targets, results):
            image_id = int(target["image_id"].item())
            boxes = result["boxes"]
            scores = result["scores"]
            labels = result["labels"]
            n_images += 1
            if len(boxes) == 0:
                continue
            xywh = boxes.clone()
            xywh[:, 2:] = xywh[:, 2:] - xywh[:, :2]
            for k in range(len(boxes)):
                preds.append({
                    "image_id": image_id,
                    "category_id": int(labels[k].item()),
                    "bbox": [float(x) for x in xywh[k].tolist()],
                    "score": float(scores[k].item()),
                })
    preds.sort(key=lambda x: (-x["score"], x["image_id"]))
    return preds, n_images


def coco_stats_dict(stats: np.ndarray) -> Dict[str, float]:
    names = ["AP", "AP50", "AP75", "APs", "APm", "APl",
             "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]
    return {n: float(v) for n, v in zip(names, stats)}


def box_iou_xywh(a: List[float], b: List[float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def prf_at_threshold(gt_anns: Dict[int, List[dict]], preds: List[dict],
                     conf_thr: float, iou_thr: float) -> Dict[str, float]:
    """Per-image greedy matching; explicit TP/FP/FN definition."""
    preds_by_img = collections.defaultdict(list)
    for p in preds:
        if p["score"] >= conf_thr:
            preds_by_img[p["image_id"]].append(p)
    tp = fp = fn = 0
    n_gt = 0
    for img_id, gts in gt_anns.items():
        n_gt += len(gts)
        matched = [False] * len(gts)
        plist = sorted(preds_by_img.get(img_id, []), key=lambda x: -x["score"])
        for p in plist:
            best_iou = 0.0
            best_j = -1
            for j, g in enumerate(gts):
                if matched[j] or int(g["category_id"]) != int(p["category_id"]):
                    continue
                v = box_iou_xywh(p["bbox"], g["bbox"])
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_j >= 0 and best_iou >= iou_thr:
                tp += 1
                matched[best_j] = True
            else:
                fp += 1
    fn = n_gt - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / n_gt if n_gt > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
        "n_gt": int(n_gt), "n_selected_preds": int(tp + fp),
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
    }


def best_f1_over_grid(gt_anns, preds, iou_thr, n_grid=201):
    best = {"f1": -1.0}
    for thr in np.linspace(0.0, 1.0, n_grid):
        r = prf_at_threshold(gt_anns, preds, float(thr), iou_thr)
        if r["f1"] > best["f1"]:
            best = {**r, "score_threshold": float(thr)}
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("-k", "--checkpoint", required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--split-root", default="VMamba/imagedata/clean_split_v2",
                    help="Dataset root containing <split>/annotations_for_training.json and images")
    ap.add_argument("--img-dir", default=None, help="Override image directory")
    ap.add_argument("--ann-file", default=None, help="Override annotation JSON")
    ap.add_argument("-o", "--output", required=True, help="Output metrics JSON path")
    ap.add_argument("--save-predictions", default=None, help="Optional COCO predictions JSON path")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--conf-threshold", type=float, default=0.73)
    ap.add_argument("--iou-threshold", type=float, default=0.5)
    ap.add_argument("--weights", choices=["ema", "model"], default="ema")
    ap.add_argument("--amp", action="store_true", help="Use autocast fp16 (default: fp32, matches training-time val evaluation)")
    ap.add_argument("--force", action="store_true", help="Allow overwriting an existing output (required for test)")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    if args.split == "test" and out_path.exists() and not args.force:
        raise SystemExit(
            f"Refusing to overwrite existing test evaluation {out_path}. "
            "The test split may be evaluated only once per run; pass --force to explicitly redo."
        )

    split_root = Path(args.split_root)
    if not split_root.is_absolute():
        split_root = REPO_ROOT / split_root
    img_dir = Path(args.img_dir) if args.img_dir else split_root / args.split
    ann_file = Path(args.ann_file) if args.ann_file else split_root / args.split / "annotations_for_training.json"
    if not img_dir.is_absolute():
        img_dir = REPO_ROOT / img_dir
    if not ann_file.is_absolute():
        ann_file = REPO_ROOT / ann_file
    if not ann_file.exists():
        raise SystemExit(f"annotation file not found: {ann_file}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cfg, model, postprocessor, data_loader = build_model_and_loader(
        args.config, img_dir, ann_file, device, use_amp=args.amp
    )
    state, ckpt_info = load_checkpoint_state(Path(args.checkpoint), weights=args.weights)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[warn] load_state_dict missing={len(missing)} unexpected={len(unexpected)}")
        if missing[:5]:
            print("  missing:", missing[:5])
        if unexpected[:5]:
            print("  unexpected:", unexpected[:5])

    preds, n_predicted_images = generate_predictions(model, postprocessor, data_loader, device,
                                                     use_amp=args.amp)

    coco_gt = COCO(str(ann_file))
    # all-images-v2: initialise an entry for EVERY image (including negative images
    # with zero annotations) so PRF/best-F1 count false positives on negative images.
    gt_anns = {int(i): [] for i in coco_gt.getImgIds()}
    for ann in coco_gt.loadAnns(coco_gt.getAnnIds()):
        gt_anns[int(ann["image_id"])].append(ann)
    n_gt = sum(len(v) for v in gt_anns.values())
    n_images = len(coco_gt.getImgIds())
    n_neg_images = sum(1 for i in coco_gt.getImgIds() if not gt_anns.get(int(i)))

    # Standard COCO 12-stat evaluation
    if preds:
        coco_dt = coco_gt.loadRes(preds)
        E = COCOeval(coco_gt, coco_dt, "bbox")
        E.params.maxDets = [1, 10, 100]
        E.evaluate(); E.accumulate(); E.summarize()
        stats = coco_stats_dict(E.stats)
        # Explicit AR50 (IoU=0.50 only, maxDets=100)
        E50 = COCOeval(coco_gt, coco_dt, "bbox")
        E50.params.iouThrs = np.array([0.5])
        E50.params.maxDets = [1, 10, 100]
        E50.evaluate(); E50.accumulate(); E50.summarize()
        stats["AR50"] = float(E50.stats[8])
        stats["AR50_maxDets1"] = float(E50.stats[6])
        stats["AR50_maxDets10"] = float(E50.stats[7])
    else:
        stats = {k: float("nan") for k in ["AP", "AP50", "AP75", "APs", "APm", "APl",
                                           "AR1", "AR10", "AR100", "ARs", "ARm", "ARl",
                                           "AR50", "AR50_maxDets1", "AR50_maxDets10"]}

    prf = prf_at_threshold(gt_anns, preds, args.conf_threshold, args.iou_threshold)
    best_f1 = best_f1_over_grid(gt_anns, preds, args.iou_threshold)

    result = {
        "tool": "tools/eval_unified.py",
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "split_role": "val (model selection only; never used for final reporting as test)" if args.split == "val"
                      else "test (final one-shot evaluation of the val-selected checkpoint)",
        "split": args.split,
        "inference_precision": "fp16-amp" if (args.amp and device.type == "cuda") else "fp32",
        "config": args.config,
        "checkpoint": ckpt_info,
        "dataset": {
            "img_dir": str(img_dir),
            "ann_file": str(ann_file),
            "ann_sha256": sha256_file(ann_file),
            "n_images": int(n_images),
            "n_instances": int(n_gt),
            "n_negative_images": int(n_neg_images),
            "n_predicted_images": int(n_predicted_images),
            "n_predictions": int(len(preds)),
        },
        "coco_metrics": stats,
        "prf_version": "all-images-v2",
        "prf_at_conf": {
            "rule": "all-images-v2: per-image greedy matching over ALL images (contrast: annotations "
                    "dict initialized for every image id including negative images); predictions sorted "
                    "by score desc, best unmatched GT by IoU, match if IoU >= iou_threshold; "
                    "precision=TP/(TP+FP), recall=TP/(TP+FN), F1=2PR/(P+R)",
            "conf_threshold": float(args.conf_threshold),
            "iou_threshold": float(args.iou_threshold),
            **prf,
        },
        "best_f1": {
            "rule": "all-images-v2: same greedy matching over ALL images; grid search over conf threshold in [0,1] with 201 points",
            "iou_threshold": float(args.iou_threshold),
            **best_f1,
        },
        "definitions": {
            "coco_metrics": "pycocotools COCOeval bbox, 101-pt AP, maxDets=100; arrays in order "
                            "[AP, AP50, AP75, APs, APm, APl, AR1, AR10, AR100, ARs, ARm, ARl]",
            "AR50": "COCOeval with iouThrs=[0.5], maxDets=100 -> stats[8] (Average Recall at IoU=0.50)",
        },
        "notes": args.notes,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.save_predictions:
        pp = Path(args.save_predictions)
        if not pp.is_absolute():
            pp = REPO_ROOT / pp
        pp.parent.mkdir(parents=True, exist_ok=True)
        pp.write_text(json.dumps(preds), encoding="utf-8")

    print(json.dumps({k: result[k] for k in ("split", "config", "dataset", "coco_metrics", "prf_at_conf")},
                     ensure_ascii=False, indent=2))
    print(f"Saved evaluation result to {out_path}")


if __name__ == "__main__":
    main()
