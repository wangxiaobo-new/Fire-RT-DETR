#!/usr/bin/env python3
"""P0 diagnostic: depth-attention weight statistics for AttnResHistoryFusion.

Loads a trained paper_v2 checkpoint, runs a few clean_split_v2 val batches in eval
mode, and records for each fusion module:
  * normalized entropy of alpha over depth candidates (0 = one-hot, 1 = uniform)
  * mean max alpha, mean per-candidate alpha (candidate order: [current, mem_0, ...])
  * fraction of pixels with max alpha < 0.5 / > 0.7

Writes JSON + markdown to revision/. Uses the `last_alpha` attribute recorded by
AttnResHistoryFusion.forward in eval mode (diagnostic only; no output change).

Usage:
  python3 tools/analysis/attnres_alpha_diagnostics.py \
      --config DEIM-main/configs/paper_v2/v2_dhf_attnres_nocoordatt_seed0.yml \
      --checkpoint outputs/paper_v2/v2_dhf_attnres_nocoordatt_seed0/best_stg2.pth
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "DEIM-main") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "DEIM-main"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.core import YAMLConfig  # noqa: E402
from engine.backbone.PResNet_dense import AttnResHistoryFusion  # noqa: E402


def load_state(ckpt_path: Path):
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(ck, dict):
        if isinstance(ck.get("ema"), dict) and "module" in ck["ema"]:
            state = ck["ema"]["module"]
            src = "ema.module"
        elif "model" in ck:
            state = ck["model"]; src = "model"
        else:
            state = ck; src = "raw"
    else:
        state = ck; src = "raw"
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    return state, src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="DEIM-main/configs/paper_v2/v2_dhf_attnres_nocoordatt_seed0.yml")
    ap.add_argument("--checkpoint", default="outputs/paper_v2/v2_dhf_attnres_nocoordatt_seed0/best_stg2.pth")
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-json", default="revision/attnres_alpha_diagnostics.json")
    ap.add_argument("--out-md", default="revision/attnres_alpha_diagnostics.md")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cfg = YAMLConfig(args.config, resume=None)
    for k in ("PResNet", "PResNet_dense", "HGNetv2"):
        if k in cfg.yaml_cfg and isinstance(cfg.yaml_cfg[k], dict):
            cfg.yaml_cfg[k]["pretrained"] = False
    model = cfg.model.to(device).eval()
    state, src = load_state(REPO_ROOT / args.checkpoint)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"loaded {args.checkpoint} ({src}); missing={len(missing)} unexpected={len(unexpected)}")

    modules = {name: m for name, m in model.named_modules() if isinstance(m, AttnResHistoryFusion)}
    print("AttnRes modules:", len(modules), sorted(modules))
    loader = cfg.val_dataloader
    acc = {name: {"T": None, "n": 0, "ent_sum": 0.0, "max_sum": 0.0,
                  "low_max": 0, "high_max": 0, "w_sum": None}
           for name in modules}

    with torch.no_grad():
        for bi, (samples, targets) in enumerate(loader):
            if bi >= args.batches:
                break
            if isinstance(samples, dict):
                samples = samples["image"]
            samples = samples.to(device)
            _ = model(samples)
            for name, mod in modules.items():
                a = mod.last_alpha
                if a is None:
                    continue
                # a: (B, T, H, W), fp dtype; use fp32 stats
                af = a.float()
                B, T, H, W = af.shape
                ent = -(af.clamp_min(1e-12) * af.clamp_min(1e-12).log()).sum(dim=1)
                ent_norm = ent / math.log(T)
                mx = af.max(dim=1).values
                wmean = af.mean(dim=(0, 2, 3))  # (T,)
                st = acc[name]
                st["T"] = T
                st["n"] += B * H * W
                st["ent_sum"] += float(ent_norm.sum().item())
                st["max_sum"] += float(mx.sum().item())
                st["low_max"] += int((mx < 0.5).sum().item())
                st["high_max"] += int((mx > 0.7).sum().item())
                if st["w_sum"] is None:
                    st["w_sum"] = w_sum = torch.zeros(T, dtype=torch.float64)
                else:
                    w_sum = st["w_sum"]
                st["w_sum"] = w_sum + wmean.double().cpu() * (B * H * W)
            for mod in modules.values():
                mod.last_alpha = None
            if device.type == "cuda":
                torch.cuda.empty_cache()

    rows = []
    for name in sorted(modules):
        st = acc[name]
        n = max(st["n"], 1)
        T = st["T"] or 0
        weight_parts = (st["w_sum"] / n).tolist() if st["w_sum"] is not None else []
        rows.append({
            "module": name,
            "num_candidates_T": T,
            "n_positions": st["n"],
            "mean_norm_entropy": st["ent_sum"] / n,
            "uniform_norm_entropy": 1.0,
            "mean_max_alpha": st["max_sum"] / n,
            "uniform_max_alpha": (1.0 / T) if T else None,
            "frac_pixels_max_lt_0.5": st["low_max"] / n,
            "frac_pixels_max_gt_0.7": st["high_max"] / n,
            "mean_alpha_per_candidate": [round(x, 4) for x in weight_parts],
        })
    summary = {
        "config": args.config,
        "checkpoint": args.checkpoint,
        "weights_source": src,
        "batches": args.batches,
        "n_modules": len(rows),
        "modules": rows,
    }
    out_json = REPO_ROOT / args.out_json
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = ["# AttnRes depth-attention weight diagnostics (P0)\n",
          f"- config: `{args.config}`",
          f"- checkpoint: `{args.checkpoint}` ({src})",
          f"- batches: {args.batches}; positions counted per module: {rows[0]['n_positions'] if rows else 0}",
          "- normalized entropy = entropy / log(T): 1.0 = uniform softmax, 0 = one-hot selection",
          "- candidate order: [current_mem, mem_0, mem_1, ...]\n",
          "| module | T | norm_entropy | mean_max_alpha | uniform_max(1/T) | frac max<0.5 | frac max>0.7 | mean alpha per candidate |",
          "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        md.append(f"| {r['module']} | {r['num_candidates_T']} | {r['mean_norm_entropy']:.4f} | "
                  f"{r['mean_max_alpha']:.4f} | {r['uniform_max_alpha']:.4f} | "
                  f"{r['frac_pixels_max_lt_0.5']:.4f} | {r['frac_pixels_max_gt_0.7']:.4f} | "
                  f"{r['mean_alpha_per_candidate']} |")
    (REPO_ROOT / args.out_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2)[:1500])
    print(f"Wrote {out_json} and {args.out_md}")


if __name__ == "__main__":
    main()
