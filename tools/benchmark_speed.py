#!/usr/bin/env python3
"""Unified efficiency benchmark for paper_v2 configs (B4 / R1-8 / R3-6).

Protocol (recorded into the output JSON):
  * input 512x512 (matches training/eval resolution), batch size 1, pure model forward
  * device: single GPU (default cuda:0), FP32 by default; optional --amp (fp16 autocast)
  * warm-up iterations (default 50) then timed iterations (default 200) with
    torch.cuda.synchronize; report mean / std / median latency and FPS
  * excludes image preprocessing/post-processing/NMS by design; protocol string is
    written to JSON so tables can state it explicitly
  * reports Params, FLOPs (calflops if available) and peak GPU memory

Usage:
  python3 tools/benchmark_speed.py \
      --configs DEIM-main/configs/paper_v2/v2_base_seed0.yml \
                DEIM-main/configs/paper_v2/v2_dcca_seed0.yml \
                DEIM-main/configs/paper_v2/v2_full_seed0.yml \
      --out revision/benchmark_speed_fp32.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "DEIM-main") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "DEIM-main"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.core import YAMLConfig  # noqa: E402


def build_model(config_path: str, device: torch.device):
    cfg = YAMLConfig(config_path, resume=None)
    for key in ("PResNet", "PResNet_dense", "HGNetv2"):
        if key in cfg.yaml_cfg and isinstance(cfg.yaml_cfg[key], dict):
            cfg.yaml_cfg[key]["pretrained"] = False
    model = cfg.model.eval().to(device)
    if hasattr(model, "deploy"):
        model = model.deploy().eval()
    return model


def count_flops(model, input_shape):
    try:
        from calflops import calculate_flops
        flops, macs, params = calculate_flops(
            model=model, input_shape=input_shape, output_as_string=False,
            output_precision=4, print_results=False,
        )
        return float(flops), float(macs), float(params)
    except Exception as e:  # pragma: no cover - optional dependency
        print(f"[warn] calflops unavailable/failed: {e}")
        return None, None, None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--out", default="revision/benchmark_speed.json")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--input-size", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--amp", action="store_true", help="Use fp16 autocast (default FP32)")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for benchmark_speed.py")
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = True

    results = []
    for config_path in args.configs:
        model = build_model(config_path, device)
        n_params = int(sum(p.numel() for p in model.parameters()))
        input_shape = (args.batch_size, 3, args.input_size, args.input_size)
        flops, macs, _ = count_flops(model, input_shape)
        x = torch.randn(*input_shape, device=device)

        def forward_once():
            if args.amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    return model(x)
            return model(x)

        with torch.no_grad():
            for _ in range(args.warmup):
                forward_once()
            torch.cuda.synchronize()
            if hasattr(torch.cuda, "reset_peak_memory_stats"):
                torch.cuda.reset_peak_memory_stats()
            times_ms = []
            for _ in range(args.iters):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                forward_once()
                torch.cuda.synchronize()
                times_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if hasattr(torch.cuda, "max_memory_allocated") else None
        mean_ms = statistics.mean(times_ms)
        std_ms = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0
        med_ms = statistics.median(times_ms)
        row = {
            "config": config_path,
            "input_size": args.input_size,
            "batch_size": args.batch_size,
            "precision": "fp16-amp" if args.amp else "fp32",
            "warmup_iters": args.warmup,
            "timed_iters": args.iters,
            "params": n_params,
            "params_M": round(n_params / 1e6, 3),
            "flops_G": round(flops / 1e9, 4) if flops else None,
            "macs_G": round(macs / 1e9, 4) if macs else None,
            "latency_ms_mean": round(mean_ms, 3),
            "latency_ms_std": round(std_ms, 3),
            "latency_ms_median": round(med_ms, 3),
            "fps_mean": round(1000.0 / mean_ms, 2),
            "peak_cuda_mem_GB": round(peak_mem_gb, 3) if peak_mem_gb is not None else None,
        }
        results.append(row)
        print(json.dumps(row, ensure_ascii=False))
        del model, x
        torch.cuda.empty_cache()

    payload = {
        "tool": "tools/benchmark_speed.py",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": (
            f"single GPU {torch.cuda.get_device_name(device)}, input {args.input_size}x{args.input_size}, "
            f"batch {args.batch_size}, {'fp16 autocast' if args.amp else 'fp32'}, "
            f"warmup {args.warmup} iters, timed {args.iters} iters with cuda.synchronize; "
            "pure model forward only (preprocessing/postprocessing/NMS excluded)"
        ),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(device),
        "results": results,
    }
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved benchmark results to {out}")


if __name__ == "__main__":
    main()
