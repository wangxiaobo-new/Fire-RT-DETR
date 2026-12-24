#!/usr/bin/env python3
"""Build a leakage-free group-level train/val/test split for the flame dataset.

Problem addressed (Reviewer 1-3 / Reviewer 2-7):
  The legacy ``VMamba/imagedata/newdata`` split was produced by image-level random
  splitting of a pool that already contained offline augmented copies
  (``*_aug_0`` / ``*_aug_1``).  Consequently 332 source-image groups appear in more
  than one subset and 17 exact-md5 duplicate pairs cross subsets.

This script:
  1. Collects all images + annotations from the existing three subset JSONs.
  2. Groups files by source-image stem (strips ``_aug_<k>`` and the extension), so an
     original image and all of its offline augmentations always stay together.
  3. Deduplicates groups that are exact md5 copies of each other, and merges groups
     that are perceptual near-duplicates (8x8 pHash, Hamming distance <= --phash-threshold).
  4. Performs a group-level, source-stratified 8:1:1 split with a fixed seed.
  5. Writes a fresh dataset tree (symlink-free copies) with clean COCO JSONs:
       train: original + all augmented copies of its groups (augmentation only in train)
       val/test: original images only (no offline-augmented copies)
  6. Writes ``split_manifest.json`` (hashes, group assignment, integrity checks) and
     a markdown audit report.

Usage:
  python3 scripts/build_clean_split.py \
      --newdata-root VMamba/imagedata/newdata \
      --out-root VMamba/imagedata/clean_split_v2 \
      --seed 42
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from scipy.fftpack import dct

SPLITS = ("train", "val", "test")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
AUG_RE = re.compile(r"_aug_\d+$", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_image(name: str) -> bool:
    return name.lower().endswith(IMG_EXTS)


def stem_key(filename: str) -> str:
    """Group key: filename without extension and without trailing ``_aug_<k>``."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    stem = AUG_RE.sub("", stem)
    return stem.lower()


def is_augmented(filename: str) -> bool:
    stem = os.path.splitext(os.path.basename(filename))[0]
    return bool(AUG_RE.search(stem))


def source_category(filename: str) -> str:
    """Coarse source bucket derived from the legacy merged filenames."""
    base = os.path.basename(filename).lower()
    if base.startswith("fire_"):
        return "fire"
    if base.startswith("img_"):
        return "img"
    if base.startswith("jpegimages"):
        return "JPEGImages"
    return "other"


def phash64(path: Path) -> np.ndarray:
    """64-bit perceptual hash (8x8 low-frequency DCT signs)."""
    im = Image.open(path).convert("L").resize((32, 32), Image.LANCZOS)
    a = np.asarray(im, dtype=np.float32)
    d = dct(dct(a, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8]
    return (d > d.mean()).flatten()


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def load_pool(newdata_root: Path) -> Tuple[Dict[str, dict], dict]:
    """Load all images + annotations from the three legacy subset JSONs."""
    pool: Dict[str, dict] = {}
    categories = None
    info = {}
    licenses = []
    for split in SPLITS:
        d = newdata_root / split
        ann_path = d / "annotations_for_training.json"
        if not ann_path.exists():
            ann_path = d / "annotations.json"
        data = json.loads(ann_path.read_text(encoding="utf-8"))
        if categories is None:
            categories = data.get("categories", [])
            info = data.get("info", {})
            licenses = data.get("licenses", [])
        anns_by_img = collections.defaultdict(list)
        for a in data.get("annotations", []):
            anns_by_img[a["image_id"]].append(a)
        for im in data.get("images", []):
            fn = os.path.basename(im["file_name"])
            if fn in pool:
                raise ValueError(f"duplicate filename across legacy splits: {fn}")
            disk = d / fn
            if not disk.exists():
                raise FileNotFoundError(f"image listed in json but missing on disk: {disk}")
            pool[fn] = {
                "legacy_split": split,
                "path": disk,
                "image": im,
                "annotations": anns_by_img[im["id"]],
            }
    if categories is None:
        raise RuntimeError("no subset annotations found")
    return pool, {"categories": categories, "info": info, "licenses": licenses}


def build_groups(pool: Dict[str, dict]) -> Dict[str, dict]:
    """Group files by source-image stem."""
    groups: Dict[str, dict] = {}
    for fn, rec in pool.items():
        key = stem_key(fn)
        g = groups.setdefault(
            key,
            {
                "stem_key": key,
                "originals": [],
                "augmented": [],
                "source": source_category(fn),
            },
        )
        if is_augmented(fn):
            g["augmented"].append(fn)
        else:
            g["originals"].append(fn)
    for key, g in groups.items():
        if not g["originals"]:
            raise ValueError(f"group {key} has no original (non-augmented) image")
        g["originals"].sort()
        g["augmented"].sort()
        # canonical original: prefer one with annotations, then lexicographically first
        originals_sorted = sorted(
            g["originals"],
            key=lambda f: (0 if len(pool[f]["annotations"]) > 0 else 1, f),
        )
        g["canonical"] = originals_sorted[0]
        g["source"] = source_category(g["canonical"])
    return groups


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--newdata-root", default="VMamba/imagedata/newdata")
    ap.add_argument("--out-root", default="VMamba/imagedata/clean_split_v2")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", nargs=3, type=float, default=[0.8, 0.1, 0.1])
    ap.add_argument("--phash-threshold", type=int, default=4,
                    help="Merge source groups with pHash64 Hamming distance <= this value")
    ap.add_argument("--manifest-copy", default="revision/data_split_v2_manifest.json")
    ap.add_argument("--report", default="revision/data_audit.md")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    newdata_root = Path(args.newdata_root)
    if not newdata_root.is_absolute():
        newdata_root = repo_root / newdata_root
    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = repo_root / out_root
    if out_root.exists():
        if not args.overwrite:
            raise SystemExit(f"{out_root} already exists; pass --overwrite to rebuild")
        shutil.rmtree(out_root)

    pool, meta = load_pool(newdata_root)
    groups = build_groups(pool)
    group_keys = sorted(groups)
    idx = {k: i for i, k in enumerate(group_keys)}
    uf = UnionFind(len(group_keys))

    # --- exact duplicate detection among originals (md5) ---
    md5_map: Dict[str, List[str]] = collections.defaultdict(list)
    md5_by_group: Dict[str, str] = {}
    for k in group_keys:
        canon = groups[k]["canonical"]
        h = md5_file(pool[canon]["path"])
        md5_by_group[k] = h
        md5_map[h].append(k)
    exact_pairs = []
    for h, ks in md5_map.items():
        if len(ks) > 1:
            for other in ks[1:]:
                exact_pairs.append((ks[0], other))
                uf.union(idx[ks[0]], idx[other])

    # --- perceptual near-duplicate detection (8x8 pHash) ---
    phashes = {}
    for k in group_keys:
        canon = groups[k]["canonical"]
        phashes[k] = phash64(pool[canon]["path"])
    near_pairs = []
    th = int(args.phash_threshold)
    if th >= 0:
        H = np.stack([phashes[k] for k in group_keys])
        for i in range(len(group_keys)):
            dist = np.count_nonzero(H[i + 1:] != H[i], axis=1)
            for off in np.where(dist <= th)[0]:
                j = i + 1 + int(off)
                near_pairs.append((group_keys[i], group_keys[j], int(dist[off])))
                uf.union(i, j)

    # Build deduplicated clusters
    clusters: Dict[int, List[str]] = collections.defaultdict(list)
    for i, k in enumerate(group_keys):
        clusters[uf.find(i)].append(k)
    for cid in clusters:
        clusters[cid].sort()

    # Canonical group of a cluster: prefer group whose canonical original has annotations,
    # then lexicographically smallest canonical filename.
    cluster_info = {}
    for cid, members in clusters.items():
        members_sorted = sorted(
            members,
            key=lambda k: (0 if len(pool[groups[k]["canonical"]]["annotations"]) > 0 else 1,
                           groups[k]["canonical"]),
        )
        canonical_group = groups[members_sorted[0]]
        cluster_info[cid] = {
            "members": members,
            "canonical_group": canonical_group["stem_key"],
            "canonical_file": canonical_group["canonical"],
            "source": canonical_group["source"],
        }

    # --- Group-level stratified split ---
    rng = random.Random(args.seed)
    split_groups: Dict[str, List[int]] = {s: [] for s in SPLITS}
    by_source: Dict[str, List[int]] = collections.defaultdict(list)
    for cid, ci in cluster_info.items():
        by_source[ci["source"]].append(cid)
    r_train, r_val, _ = args.ratios
    for source in sorted(by_source):
        cids = sorted(by_source[source])
        rng.shuffle(cids)
        n = len(cids)
        n_train = int(round(n * r_train))
        n_val = int(round(n * r_val))
        # keep at least one per split when possible
        if n >= 3 and n_val == 0:
            n_val = 1
        n_test = n - n_train - n_val
        if n >= 3 and n_test <= 0:
            n_test = 1
            n_train = n - n_val - n_test
        for i, cid in enumerate(cids):
            if i < n_train:
                split_groups["train"].append(cid)
            elif i < n_train + n_val:
                split_groups["val"].append(cid)
            else:
                split_groups["test"].append(cid)

    # --- Materialise files per split ---
    out_manifest = {
        "version": "clean_split_v2",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_newdata": str(newdata_root.relative_to(repo_root)) if newdata_root.is_relative_to(repo_root) else str(newdata_root),
        "seed": args.seed,
        "ratios": list(args.ratios),
        "grouping_rule": "stem without _aug_<k> and extension (case-insensitive); original + all aug copies stay together",
        "dedup_rules": {
            "exact_duplicate": "md5 of canonical original image",
            "near_duplicate": f"8x8 pHash64 Hamming distance <= {th}",
        },
        "dedup_stats": {
            "n_original_stems": len(group_keys),
            "n_clusters_after_dedup": len(clusters),
            "n_exact_duplicate_pairs": len(exact_pairs),
            "n_near_duplicate_pairs": len(near_pairs),
            "n_merged_groups": sum(len(v) - 1 for v in clusters.values()),
            "exact_duplicate_pairs": [list(p) for p in exact_pairs],
            "near_duplicate_pairs": [{"a": a, "b": b, "phash_distance": d} for a, b, d in near_pairs],
        },
        "splits": {},
        "integrity_checks": {},
    }

    split_jsons = {}
    used_filenames = set()
    skipped_orphans = []
    for split in SPLITS:
        out_dir = out_root / split
        out_dir.mkdir(parents=True, exist_ok=True)
        images_out = []
        anns_out = []
        ann_id = 1
        img_id = 1
        source_counts = collections.Counter()
        n_orig = n_aug = n_neg = 0
        groups_out = []
        for cid in sorted(split_groups[split]):
            ci = cluster_info[cid]
            g = groups[ci["canonical_group"]]
            files = [g["canonical"]] if split != "train" else ([g["canonical"]] + g["augmented"])
            # For train, also include all augmented copies of every member group? No:
            # dropped duplicate groups are removed entirely to avoid duplicate-data leakage.
            for fn in files:
                rec = pool[fn]
                if fn in used_filenames:
                    raise ValueError(f"file selected twice: {fn}")
                used_filenames.add(fn)
                shutil.copy2(rec["path"], out_dir / fn)
                im = dict(rec["image"])
                old_img_id = im["id"]
                im["id"] = img_id
                im["file_name"] = fn
                images_out.append(im)
                img_id += 1
                if is_augmented(fn):
                    n_aug += 1
                else:
                    n_orig += 1
                    if not rec["annotations"]:
                        n_neg += 1
                for a in rec["annotations"]:
                    na = dict(a)
                    na["id"] = ann_id
                    na["image_id"] = im["id"]
                    ann_id += 1
                    anns_out.append(na)
            source_counts[ci["source"]] += 1
            groups_out.append({
                "cluster_id": cid,
                "canonical_stem": ci["canonical_group"],
                "canonical_file": ci["canonical_file"],
                "source": ci["source"],
                "members": ci["members"],
                "files": files,
            })
        data = {
            "info": meta.get("info", {}),
            "licenses": meta.get("licenses", []),
            "categories": meta["categories"],
            "images": images_out,
            "annotations": anns_out,
        }
        # write both names: training config uses annotations_for_training.json
        for name in ("annotations.json", "annotations_for_training.json"):
            p = out_dir / name
            p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        split_jsons[split] = data
        out_manifest["splits"][split] = {
            "n_groups": len(groups_out),
            "n_images": len(images_out),
            "n_original_images": n_orig,
            "n_augmented_images": n_aug,
            "n_annotations": len(anns_out),
            "n_negative_images": n_neg,
            "sources": dict(sorted(source_counts.items())),
            "annotations_sha256": sha256_file(out_dir / "annotations_for_training.json"),
            "groups": groups_out,
        }

    # --- Integrity checks on the new split ---
    fn_to_split = {}
    for split in SPLITS:
        for fn in [im["file_name"] for im in split_jsons[split]["images"]]:
            fn_to_split[fn] = split
    # 1) no source group appears in more than one split
    group_splits = collections.defaultdict(set)
    for split in SPLITS:
        for g in out_manifest["splits"][split]["groups"]:
            group_splits[g["canonical_stem"]].add(split)
    multi_group = [k for k, v in group_splits.items() if len(v) > 1]
    # 2) no md5 duplicate across splits
    md5_splits = collections.defaultdict(set)
    for split in SPLITS:
        for im in split_jsons[split]["images"]:
            md5_splits[md5_file(out_root / split / im["file_name"])].add(split)
    cross_md5 = [h for h, v in md5_splits.items() if len(v) > 1]
    # 3) val/test contain no augmented files
    val_aug = [im["file_name"] for im in split_jsons["val"]["images"] if is_augmented(im["file_name"])]
    test_aug = [im["file_name"] for im in split_jsons["test"]["images"] if is_augmented(im["file_name"])]
    # 4) every remaining file referenced by JSON exists on disk and vice versa
    missing = []
    for split in SPLITS:
        d = out_root / split
        disk = {f for f in os.listdir(d) if is_image(f)}
        listed = {im["file_name"] for im in split_jsons[split]["images"]}
        if disk != listed:
            missing.append((split, sorted(listed - disk), sorted(disk - listed)))
    out_manifest["integrity_checks"] = {
        "source_groups_spanning_splits": len(multi_group),
        "cross_split_exact_md5_duplicates": len(cross_md5),
        "val_augmented_images": len(val_aug),
        "test_augmented_images": len(test_aug),
        "disk_json_mismatches": missing,
        "all_images_accounted": len(used_filenames),
    }
    assert not multi_group and not cross_md5 and not val_aug and not test_aug and not missing, out_manifest["integrity_checks"]

    manifest_path = out_root / "split_manifest.json"
    manifest_path.write_text(json.dumps(out_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.manifest_copy:
        cp = Path(args.manifest_copy)
        if not cp.is_absolute():
            cp = repo_root / cp
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps(out_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- Markdown audit report ---
    lines = []
    lines.append("# 数据审计与干净划分（clean_split_v2）\n")
    lines.append(f"> 生成时间：{out_manifest['created_at']}  ")
    lines.append("> 脚本：`scripts/build_clean_split.py`  ")
    lines.append(f"> 清单：`revision/data_split_v2_manifest.json`（含 sha256、分组与完整性检查）\n")
    lines.append("## 1. 旧划分审计（newdata）\n")
    old_group_splits = collections.defaultdict(list)
    for fn, rec in pool.items():
        old_group_splits[stem_key(fn)].append((rec["legacy_split"], fn))
    old_multi = [k for k, v in old_group_splits.items() if len({s for s, _ in v}) > 1]
    lines.append(f"- 原始图像组（按原始文件名 stem 归并 `_aug_*`）：**{len(group_keys)}** 组")
    lines.append(f"- 旧划分中跨子集分布的同源组：**{len(old_multi)}** / {len(group_keys)}"
                 f"（{len(old_multi)/len(group_keys):.1%}）")
    lines.append(f"- 旧划分中 md5 精确重复（原始图之间）：**{len(exact_pairs)}** 对")
    lines.append(f"- 旧划分中 pHash64 ≤ {th} 近重复对：**{len(near_pairs)}** 对")
    lines.append("- 旧划分各子集：\n")
    lines.append("| 旧子集 | 图像数 | 原图数 | 增强图数 | 实例数 | 无标注负样本 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for split in SPLITS:
        recs = [pool[fn] for fn in pool if pool[fn]["legacy_split"] == split]
        n_o = sum(1 for r in recs if not is_augmented(os.path.basename(r["path"].name)))
        n_a = len(recs) - n_o
        n_ann = sum(len(r["annotations"]) for r in recs)
        n_neg = sum(1 for r in recs if not is_augmented(r["path"].name) and not r["annotations"])
        lines.append(f"| {split} | {len(recs)} | {n_o} | {n_a} | {n_ann} | {n_neg} |")
    lines.append("\n## 2. 去重与分组规则\n")
    lines.append("- 分组键：去掉 `_aug_<k>` 后缀与扩展名后的原始文件名 stem（不区分大小写）；"
                 "同一原始图像的所有增强副本始终与原始图同组。")
    lines.append("- 精确去重：原始图 md5 相同则合并为同一组。")
    lines.append(f"- 近重复去重：原始图 8×8 pHash64 汉明距离 ≤ {th} 时合并为同一组。")
    lines.append(f"- 合并后：**{len(clusters)}** 个独立组（丢弃/合并 {out_manifest['dedup_stats']['n_merged_groups']} 个重复组）。")
    lines.append("- 按来源分层（fire / img / JPEGImages）后，以固定随机种子 group-level 8:1:1 划分。")
    lines.append("- 增强图策略：**仅训练集**包含离线增强图；val/test 只使用未增强的原始图像。")
    lines.append("\n## 3. 新划分统计（clean_split_v2）\n")
    lines.append("| 子集 | 组数 | 图像数 | 原图数 | 增强图数 | 实例数 | 无标注负样本 | 来源分布 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for split in SPLITS:
        s = out_manifest["splits"][split]
        lines.append(f"| {split} | {s['n_groups']} | {s['n_images']} | {s['n_original_images']} | "
                     f"{s['n_augmented_images']} | {s['n_annotations']} | {s['n_negative_images']} | {s['sources']} |")
    lines.append("\n## 4. 完整性检查\n")
    ic = out_manifest["integrity_checks"]
    lines.append(f"- 跨子集同源组：**{ic['source_groups_spanning_splits']}**")
    lines.append(f"- 跨子集 md5 精确重复：**{ic['cross_split_exact_md5_duplicates']}**")
    lines.append(f"- val/test 中的增强图：**{ic['val_augmented_images']} / {ic['test_augmented_images']}**")
    lines.append(f"- 磁盘与 JSON 不一致：**{len(ic['disk_json_mismatches'])}**")
    lines.append(f"- 入选文件总数：**{ic['all_images_accounted']}**")
    lines.append("\n## 5. 使用方式\n")
    lines.append("- 训练配置 `train_dataloader` 指向 `VMamba/imagedata/clean_split_v2/train`，"
                 "`val_dataloader` 指向 `VMamba/imagedata/clean_split_v2/val`。")
    lines.append("- 测试集仅在最终阶段通过 `tools/eval_unified.py --split test` 一次性评估。")
    report_text = "\n".join(lines) + "\n"
    if args.report:
        rp = Path(args.report)
        if not rp.is_absolute():
            rp = repo_root / rp
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(report_text, encoding="utf-8")

    print(json.dumps({k: v for k, v in out_manifest.items() if k != "splits"}, ensure_ascii=False, indent=2))
    for s in SPLITS:
        sm = dict(out_manifest["splits"][s])
        sm.pop("groups")
        print(s, json.dumps(sm, ensure_ascii=False))
    print(f"Wrote dataset to {out_root}")
    print(f"Manifest copy: {args.manifest_copy}")
    print(f"Audit report: {args.report}")


if __name__ == "__main__":
    main()
