#!/usr/bin/env python3
"""Merge images from multiple folders and combine COCO-style JSONs into one.

Usage: python3 scripts/merge_firedata.py
"""
import json
import os
import shutil
from pathlib import Path


# script is placed in /home/wxb/mamba-main/scripts, use parents[1] to reach repo root
BASE = Path(__file__).resolve().parents[1] / "VMamba" / "imagedata" / "firedata"
SRC_DIRS = ["fire", "img", "JPEGImages"]
LABEL_FILES = ["fire_label/fire_label.json", "img_labels/image_label.json", "JPEGImages_labels/JPEGImages_labels.json"]
DEST = BASE / "packaging_result"
DEST_IMGS = DEST / "JPEGImages"


def load_json_safe(p: Path):
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        # empty file might give None or {}
        if not data:
            return None
        return data
    except Exception:
        return None


def find_source_file(basename):
    for d in SRC_DIRS:
        cand = BASE / d / basename
        if cand.exists():
            return cand, d
    # try recursive search inside each src dir
    for d in SRC_DIRS:
        cand = BASE / d
        if cand.exists():
            for p in cand.rglob(basename):
                return p, d
    return None, None


def main():
    DEST_IMGS.mkdir(parents=True, exist_ok=True)

    merged = {
        "info": {},
        "licenses": [],
        "categories": [],
        "images": [],
        "annotations": [],
    }

    next_image_id = 1
    next_ann_id = 1

    for lf in LABEL_FILES:
        p = BASE / lf
        data = load_json_safe(p)
        if not data:
            print(f"skip missing/empty label file: {p}")
            continue

        if not merged["licenses"] and data.get("licenses"):
            merged["licenses"] = data.get("licenses")
        if not merged["info"] and data.get("info"):
            merged["info"] = data.get("info")

        # unify categories (by id+name)
        for c in data.get("categories", []):
            if not any((existing.get("id") == c.get("id") and existing.get("name") == c.get("name")) for existing in merged["categories"]):
                merged["categories"].append(c)

        old_to_new = {}
        for img in data.get("images", []):
            orig_file_name = img.get("file_name", "")
            basename = os.path.basename(orig_file_name)
            src_path, src_folder = find_source_file(basename)
            if src_path is None:
                print(f"WARN: source image not found for {orig_file_name}, skipping")
                continue

            new_basename = f"{src_folder}_{basename}"
            dst_path = DEST_IMGS / new_basename
            try:
                shutil.copy2(src_path, dst_path)
            except Exception as e:
                print(f"ERROR copying {src_path} -> {dst_path}: {e}")
                continue

            new_img = img.copy()
            new_img["id"] = next_image_id
            new_img["file_name"] = os.path.join("JPEGImages", new_basename)
            merged["images"].append(new_img)
            old_to_new[img.get("id")] = next_image_id
            next_image_id += 1

        for ann in data.get("annotations", []):
            old_img_id = ann.get("image_id")
            if old_img_id not in old_to_new:
                continue
            new_ann = ann.copy()
            new_ann["id"] = next_ann_id
            new_ann["image_id"] = old_to_new[old_img_id]
            merged["annotations"].append(new_ann)
            next_ann_id += 1

    outp = DEST / "merged_labels.json"
    outp.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Merged images: {len(merged['images'])}")
    print(f"Merged annotations: {len(merged['annotations'])}")
    print(f"Output JSON: {outp}")


if __name__ == '__main__':
    main()
