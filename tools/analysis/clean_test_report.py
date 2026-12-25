#!/usr/bin/env python3
"""Clean test-set diagnostics: size statistics (B7) and false-positive breakdown (B6).

Uses:
  * GT: VMamba/imagedata/clean_split_v2/test/annotations_for_training.json
  * predictions: experiments/runs/<run_id>/pred_test.json (COCO xywh, from tools/eval_runs.py)
  * eval metrics: experiments/runs/<run_id>/eval_test.json (for best-F1 threshold and size APs)

Definitions (written into output JSON/report):
  * confidence threshold: default = best-F1 score_threshold stored in eval_test.json
    (or --conf-thr if given); all predictions below threshold are ignored.
  * matching rule: per image, predictions above threshold sorted by score descending;
    each prediction matched to the unmatched GT with maximum IoU (single class);
      TP: best IoU >= iou_thr (0.5)
      FP_duplicate: best IoU >= 0.5 but the best GT is already matched
      FP_localization: 0.3 <= best IoU < 0.5 (or best GT unmatched with IoU < iou_thr)
      FP_background: best IoU < 0.3
    (mirrors tools/analysis/detection_diagnostics.py, with threshold explicitly recorded)
  * bbox size buckets (COCO absolute area, pixel^2 at original resolution):
      small < 32^2 = 1024, medium < 96^2 = 9216, large >= 9216
    (also report relative area statistics for reference).

Usage:
  python3 tools/analysis/clean_test_report.py \
      --runs v2_full_seed0 v2_dcca_r03_seed2 ... \
      --gt VMamba/imagedata/clean_split_v2/test/annotations_for_training.json \
      --out-md revision/clean_test_report.md \
      --out-json revision/clean_test_summary.json
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS = ["v2_full_seed0", "v2_dcca_seed0", "v2_dcca_r03_seed2",
                "v2_mal_g05_seed1", "v2_dhf_attnres_nocoordatt_seed0"]


def iou_xywh(a, b):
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


def size_bucket_area(area_px2):
    if area_px2 < 32 * 32:
        return "small"
    if area_px2 < 96 * 96:
        return "medium"
    return "large"


def gt_stats(gt):
    images = {im["id"]: im for im in gt["images"]}
    anns = gt.get("annotations", [])
    ann_by_img = collections.defaultdict(list)
    for a in anns:
        ann_by_img[a["image_id"]].append(a)
    areas, ws, hs, rel_areas = [], [], [], []
    buckets = collections.Counter()
    neg_images = []
    for iid, im in images.items():
        alist = ann_by_img.get(iid, [])
        if not alist:
            neg_images.append({"image_id": iid, "file_name": im.get("file_name", "")})
            continue
        W, H = im.get("width", 512), im.get("height", 512)
        for a in alist:
            x, y, w, h = a["bbox"]
            area = w * h
            areas.append(area); ws.append(w); hs.append(h)
            rel_areas.append(area / (W * H))
            buckets[size_bucket_area(area)] += 1

    def q(vals, p):
        vals = sorted(vals)
        if not vals:
            return None
        k = (len(vals) - 1) * p
        f = math.floor(k); c = math.ceil(k)
        if f == c:
            return vals[int(k)]
        return vals[f] * (c - k) + vals[c] * (k - f)

    return {
        "n_images": len(images),
        "n_instances": len(anns),
        "n_negative_images": len(neg_images),
        "negative_images": neg_images,
        "bbox_area_px2": {
            "count": len(areas),
            "mean": statistics.mean(areas) if areas else None,
            "median": statistics.median(areas) if areas else None,
            "p10": q(areas, 0.1), "p25": q(areas, 0.25), "p75": q(areas, 0.75), "p90": q(areas, 0.9),
            "min": min(areas) if areas else None, "max": max(areas) if areas else None,
        },
        "bbox_wh_px": {
            "width_mean": statistics.mean(ws) if ws else None,
            "width_median": statistics.median(ws) if ws else None,
            "height_mean": statistics.mean(hs) if hs else None,
            "height_median": statistics.median(hs) if hs else None,
        },
        "relative_area": {
            "mean": statistics.mean(rel_areas) if rel_areas else None,
            "median": statistics.median(rel_areas) if rel_areas else None,
        },
        "coco_size_buckets": dict(buckets),
        "definition": "COCO absolute area on original image: small<1024 px^2, medium<9216 px^2, large>=9216 px^2",
    }


def error_breakdown(gt, preds, conf_thr, iou_thr=0.5, iou_loc=0.3):
    images = {im["id"]: im for im in gt["images"]}
    gt_by_img = collections.defaultdict(list)
    for a in gt.get("annotations", []):
        gt_by_img[a["image_id"]].append(a)
    pred_by_img = collections.defaultdict(list)
    for p in preds:
        if p.get("score", 0.0) >= conf_thr:
            pred_by_img[p["image_id"]].append(p)
    counts = collections.Counter()
    size_counts = collections.defaultdict(collections.Counter)
    fp_examples = []
    for iid, im in images.items():
        gts = gt_by_img.get(iid, [])
        used = set()
        plist = sorted(pred_by_img.get(iid, []), key=lambda x: -x["score"])
        for p in plist:
            best_iou, best_gt = 0.0, None
            for g in gts:
                v = iou_xywh(p["bbox"], g["bbox"])
                if v > best_iou:
                    best_iou, best_gt = v, g
            if best_iou >= iou_thr and best_gt is not None and best_gt["id"] not in used:
                etype = "TP"
                used.add(best_gt["id"])
            elif best_iou >= iou_thr and best_gt is not None and best_gt["id"] in used:
                etype = "FP_duplicate"
            elif best_iou >= iou_loc:
                etype = "FP_localization"
            else:
                etype = "FP_background"
            counts[etype] += 1
            parea = p["bbox"][2] * p["bbox"][3]
            b = size_bucket_area(parea)
            size_counts[b][etype] += 1
            if etype != "TP" and len(fp_examples) < 200:
                fp_examples.append({
                    "image_id": iid,
                    "file_name": im.get("file_name", ""),
                    "error_type": etype,
                    "score": round(float(p["score"]), 4),
                    "bbox_xywh": [round(float(x), 2) for x in p["bbox"]],
                    "best_iou_with_gt": round(float(best_iou), 4),
                    "size_bucket": b,
                    "image_has_gt": len(gts) > 0,
                })
    fp_examples.sort(key=lambda x: -x["score"])
    return {
        "conf_threshold": conf_thr,
        "iou_threshold": iou_thr,
        "iou_localization_lower": iou_loc,
        "matching_rule": "per-image greedy by score; TP if best unmatched GT IoU>=iou_thr; "
                         "duplicate if best GT already matched; localization if iou_loc<=IoU<iou_thr; else background",
        "counts": dict(counts),
        "size_bucket_counts": {k: dict(v) for k, v in size_counts.items()},
        "top_fp_examples": fp_examples[:30],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    ap.add_argument("--gt", default="VMamba/imagedata/clean_split_v2/test/annotations_for_training.json")
    ap.add_argument("--out-md", default="revision/clean_test_report.md")
    ap.add_argument("--out-json", default="revision/clean_test_summary.json")
    args = ap.parse_args()
    gt_path = REPO_ROOT / args.gt
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    gstats = gt_stats(gt)
    results = {"gt_stats": gstats, "runs": {}}
    md = []
    md.append("# Clean test diagnostics (B6 false positives + B7 size analysis)\n")
    md.append(f"> GT: `{args.gt}`; test images {gstats['n_images']}, instances {gstats['n_instances']}, "
              f"negative images {gstats['n_negative_images']}.\n")
    md.append("## 1. GT size statistics (B7)\n")
    a = gstats["bbox_area_px2"]
    md.append(f"- bbox area px^2: mean={a['mean']:.1f}, median={a['median']:.1f}, "
              f"p10={a['p10']:.1f}, p25={a['p25']:.1f}, p75={a['p75']:.1f}, p90={a['p90']:.1f}, "
              f"min={a['min']:.1f}, max={a['max']:.1f}")
    md.append(f"- bbox width px: mean={gstats['bbox_wh_px']['width_mean']:.1f}, median={gstats['bbox_wh_px']['width_median']:.1f}; "
              f"height px: mean={gstats['bbox_wh_px']['height_mean']:.1f}, median={gstats['bbox_wh_px']['height_median']:.1f}")
    md.append(f"- relative area: mean={gstats['relative_area']['mean']:.4f}, median={gstats['relative_area']['median']:.4f}")
    md.append(f"- COCO absolute-size buckets: {gstats['coco_size_buckets']}\n")
    md.append("## 2. Per-run size metrics (from eval_test.json) & FP breakdown (B6)\n")
    md.append("| run | test AP | AP50 | AP75 | APs | APm | APl | conf_thr | TP | FP_bg | FP_dup | FP_loc | bestF1 |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rid in args.runs:
        run_dir = REPO_ROOT / "experiments" / "runs" / rid
        pred_path = run_dir / "pred_test.json"
        eval_path = run_dir / "eval_test.json"
        if not pred_path.exists() or not eval_path.exists():
            print(f"[skip] {rid}: missing pred/eval")
            continue
        ev = json.loads(eval_path.read_text(encoding="utf-8"))
        preds = json.loads(pred_path.read_text(encoding="utf-8"))
        bf = ev.get("best_f1", {})
        conf = args.conf_thr if getattr(args, "conf_thr", None) is not None else float(bf.get("score_threshold", 0.5))
        eb = error_breakdown(gt, preds, conf_thr=conf)
        results["runs"][rid] = {"eval_test": ev.get("coco_metrics"), "best_f1": bf, "error_breakdown": eb}
        m = ev["coco_metrics"]
        c = eb["counts"]
        md.append(f"| {rid} | {m['AP']:.4f} | {m['AP50']:.4f} | {m['AP75']:.4f} | {m['APs']:.4f} | "
                  f"{m['APm']:.4f} | {m['APl']:.4f} | {conf:.3f} | {c.get('TP',0)} | "
                  f"{c.get('FP_background',0)} | {c.get('FP_duplicate',0)} | {c.get('FP_localization',0)} | "
                  f"{bf.get('f1', float('nan')):.3f} |")
        print(rid, "conf", conf, "counts", dict(c))
    md.append("\n## 3. Definitions\n")
    md.append("- Confidence threshold: per-run best-F1 threshold from `eval_test.json` (unless overridden); "
              "TP/FP classification uses per-image greedy matching with IoU thresholds 0.5 / 0.3 (see JSON).")
    md.append("- Size buckets: COCO absolute area on original 512x512 images (small < 1024 px^2, medium < 9216 px^2, large >= 9216 px^2).")
    md.append("- Negative test images are included; predictions on them contribute background/duplicate FPs.")
    out_json = REPO_ROOT / args.out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md = REPO_ROOT / args.out_md
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} and {out_md}")


if __name__ == "__main__":
    main()
