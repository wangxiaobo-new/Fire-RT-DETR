import argparse
import json
import math
import os
from typing import Iterable, List, Optional, Tuple

import numpy as np
import torch


def _as_tensor(obj) -> torch.Tensor:
    if torch.is_tensor(obj):
        return obj
    if isinstance(obj, np.ndarray):
        return torch.from_numpy(obj)
    raise TypeError(f"Unsupported object type: {type(obj)}")


def _pick_from_dict(obj: dict, key: Optional[str]) -> torch.Tensor:
    if key is not None:
        if key not in obj:
            raise KeyError(f"Key '{key}' not found in checkpoint dict.")
        return _as_tensor(obj[key])

    # auto-try common keys
    for k in ["feat", "feats", "feature", "features", "tensor", "x", "map", "maps"]:
        if k in obj:
            return _as_tensor(obj[k])
    # try first tensor-like item
    for v in obj.values():
        if torch.is_tensor(v) or isinstance(v, np.ndarray):
            return _as_tensor(v)
    raise ValueError("No tensor-like value found in checkpoint dict.")


def load_tensor(path: str, key: Optional[str]) -> torch.Tensor:
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        t = _pick_from_dict(obj, key)
    else:
        t = _as_tensor(obj)

    # normalize shape to (C, H, W)
    if t.ndim == 4:
        t = t[0]
    elif t.ndim == 2:
        t = t.unsqueeze(0)
    if t.ndim != 3:
        raise ValueError(f"Expected tensor with shape (C,H,W) or (1,C,H,W). Got {tuple(t.shape)}")
    return t


def select_channels(t: torch.Tensor, channels: Optional[Iterable[int]], num: int) -> List[int]:
    c = t.shape[0]
    if channels:
        sel = [int(i) for i in channels if 0 <= int(i) < c]
        if not sel:
            raise ValueError("Provided channels are out of range.")
        return sel
    if c <= num:
        return list(range(c))
    idx = np.linspace(0, c - 1, num=num, dtype=int)
    return list(dict.fromkeys(idx.tolist()))


def plot_grid(
    t: torch.Tensor,
    channels: List[int],
    rows: int,
    cmap: str,
    title_prefix: str,
    save_path: str,
    vmin: float,
    vmax: float,
):
    import matplotlib.pyplot as plt

    cols = math.ceil(len(channels) / rows)
    fig, axs = plt.subplots(rows, cols, squeeze=False, figsize=(cols * 3, rows * 3), dpi=150)
    for i in range(rows):
        for j in range(cols):
            idx = i * cols + j
            ax = axs[i, j]
            if idx >= len(channels):
                ax.axis("off")
                continue
            ch = channels[idx]
            img = t[ch].detach().cpu().numpy()
            im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(f"{title_prefix} ch{ch}")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.colorbar(im, ax=axs, fraction=0.015)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare HFP feature tensors before/after parameter change.")
    parser.add_argument("--before", required=True, help="Path to BEFORE tensor (.pth/.pt/.npz).")
    parser.add_argument("--after", required=True, help="Path to AFTER tensor (.pth/.pt/.npz).")
    parser.add_argument("--key", default=None, help="Optional dict key to pick tensor from checkpoint.")
    parser.add_argument("--out-dir", default="outputs/hfp_vis_compare", help="Output directory.")
    parser.add_argument("--channels", nargs="*", type=int, default=None, help="Channel indices to plot.")
    parser.add_argument("--num", type=int, default=16, help="Number of channels to auto-select if --channels not set.")
    parser.add_argument("--rows", type=int, default=4, help="Rows in the grid.")
    parser.add_argument("--cmap", type=str, default="viridis", help="Matplotlib colormap.")
    parser.add_argument("--diff", action="store_true", help="Also save diff grid (after-before).")
    args = parser.parse_args()

    before = load_tensor(args.before, args.key)
    after = load_tensor(args.after, args.key)
    if before.shape != after.shape:
        raise ValueError(f"Shape mismatch: before {tuple(before.shape)} vs after {tuple(after.shape)}")

    channels = select_channels(before, args.channels, args.num)
    vmin = min(before.min().item(), after.min().item())
    vmax = max(before.max().item(), after.max().item())

    plot_grid(
        before,
        channels,
        rows=args.rows,
        cmap=args.cmap,
        title_prefix="before",
        save_path=os.path.join(args.out_dir, "before_grid.png"),
        vmin=vmin,
        vmax=vmax,
    )
    plot_grid(
        after,
        channels,
        rows=args.rows,
        cmap=args.cmap,
        title_prefix="after",
        save_path=os.path.join(args.out_dir, "after_grid.png"),
        vmin=vmin,
        vmax=vmax,
    )

    if args.diff:
        diff = after - before
        dmax = max(diff.abs().min().item(), diff.abs().max().item())
        plot_grid(
            diff,
            channels,
            rows=args.rows,
            cmap="coolwarm",
            title_prefix="diff",
            save_path=os.path.join(args.out_dir, "diff_grid.png"),
            vmin=-dmax,
            vmax=dmax,
        )

    stats = {
        "before": {"min": float(before.min()), "max": float(before.max()), "mean": float(before.mean())},
        "after": {"min": float(after.min()), "max": float(after.max()), "mean": float(after.mean())},
    }
    if args.diff:
        stats["diff"] = {"min": float((after - before).min()), "max": float((after - before).max()), "mean": float((after - before).mean())}

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()