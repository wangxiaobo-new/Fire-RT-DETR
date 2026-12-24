#!/usr/bin/env python3
"""Generate self-contained paper_v2 experiment configs for the revision.

Rules (CLAUDE.md):
  * Configs are additive: written to ``DEIM-main/configs/paper_v2/`` only.
  * Every config explicitly contains the uniform ``freeze:`` block
    (all float parameters trainable; backbone BN stats frozen via freeze_norm).
  * ``pretrained: False`` as in the original submission.
  * Data paths point to the leakage-free ``clean_split_v2`` train/val subsets.
  * Module switches:
      - DHF:  PResNet_dense (dense_stages=[4,5], dense_fusion_mode=conv)
              vs standard PResNet.
      - CoordAtt controls:
          * CoordAtt-only: PResNet_dense with dense_stages=[],
            coordatt_stages=[4,5].
          * DHF-without-CoordAtt: dense_use_coordatt=False.
      - DCCA: HS3_HybridEncoder(use_dcca=True/False, dcca_ratio=[r_h,r_w]).
      - MAL:  DEIMCriterion.losses=['mal','boxes'] vs ['vfl','boxes'].

Usage: python3 scripts/make_paper_v2_configs.py
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "DEIM-main" / "configs" / "paper_v2"
CLEAN_ROOT = "/home/wxb/mamba-main/VMamba/imagedata/clean_split_v2"


def base_config(run_id: str, *,
                dhf: bool, dcca: bool, mal: bool,
                coordatt_stages=(),
                dense_use_coordatt: bool = True,
                dcca_ratio=(0.20, 0.20),
                gamma: float = 2.0,
                desc: str = "") -> dict:
    backbone = "PResNet_dense" if (dhf or coordatt_stages) else "PResNet"
    cfg = {
        "task": "detection",
        "model": "DEIM",
        "criterion": "DEIMCriterion",
        "postprocessor": "PostProcessor",
        "eval_spatial_size": [512, 512],
        "checkpoint_freq": 15,
        "stop_epoch": 150,
        "output_dir": f"./outputs/paper_v2/{run_id}",
        "print_freq": 200,
        "sync_bn": False,
        "find_unused_parameters": False,
        "use_amp": True,
        "scaler": {"type": "GradScaler", "enabled": True},
        "use_ema": True,
        "ema": {"type": "ModelEMA", "decay": 0.9999, "warmups": 2000, "start": 0},
        "DEIM": {
            "backbone": backbone,
            "encoder": "HS3_HybridEncoder",
            "decoder": "DFINETransformer",
        },
    }
    if backbone == "PResNet":
        cfg["PResNet"] = {
            "depth": 50,
            "variant": "d",
            "freeze_at": -1,
            "return_idx": [1, 2, 3],
            "num_stages": 4,
            "freeze_norm": True,
            "pretrained": False,
            "local_model_dir": "./weights/resnets/",
        }
    else:
        cfg["PResNet_dense"] = {
            "depth": 50,
            "variant": "d",
            "freeze_at": -1,
            "return_idx": [1, 2, 3],
            "num_stages": 4,
            "freeze_norm": True,
            "pretrained": False,
            "local_model_dir": "./weights/resnets/",
            "dense_stages": [4, 5] if dhf else [],
            "dense_memory_ratio": 0.25,
            "dense_memory_groups": 4,
            "dense_tau": 1.0,
            "dense_history_detach": False,
            "dense_fusion_mode": "conv",
            "coordatt_stages": list(coordatt_stages),
            "dense_use_coordatt": bool(dense_use_coordatt),
            "pretrained_load_mode": "resnet_only",
            "dense_log_init": True,
        }
    cfg["HS3_HybridEncoder"] = {
        "in_channels": [512, 1024, 2048],
        "feat_strides": [8, 16, 32],
        "hidden_dim": 256,
        "use_encoder_idx": [2],
        "num_encoder_layers": 1,
        "nhead": 8,
        "dim_feedforward": 1024,
        "dropout": 0.1,
        "enc_act": "gelu",
        "expansion": 1.0,
        "depth_mult": 1,
        "act": "silu",
        "version": "rt_detrv2",
        "use_dcca": bool(dcca),
        "dcca_ratio": list(dcca_ratio),
    }
    cfg["DFINETransformer"] = {
        "feat_channels": [256, 256, 256],
        "feat_strides": [8, 16, 32],
        "hidden_dim": 256,
        "num_levels": 3,
        "num_layers": 6,
        "num_queries": 300,
        "eval_idx": -1,
        "num_denoising": 100,
        "label_noise_ratio": 0.5,
        "box_noise_scale": 1.0,
        "reg_max": 32,
        "reg_scale": 4,
        "layer_scale": 1,
        "num_points": [4, 4, 4],
        "cross_attn_method": "default",
        "query_select_method": "default",
    }
    cfg["PostProcessor"] = {"num_top_queries": 300}
    cfg["use_focal_loss"] = True
    cfg["DEIMCriterion"] = {
        "weight_dict": {("loss_mal" if mal else "loss_vfl"): 1, "loss_bbox": 5, "loss_giou": 2},
        "losses": [("mal" if mal else "vfl"), "boxes"],
        "alpha": 0.75,
        "gamma": gamma,
        "use_uni_set": False,
        "matcher": {
            "type": "HungarianMatcher",
            "weight_dict": {"cost_class": 2, "cost_bbox": 5, "cost_giou": 2},
            "alpha": 0.25,
            "gamma": 2.0,
        },
    }
    cfg["num_classes"] = 1
    cfg["remap_mscoco_category"] = True
    cfg["evaluator"] = {"type": "CocoEvaluator", "iou_types": ["bbox"]}
    cfg["train_dataloader"] = {
        "type": "DataLoader",
        "total_batch_size": 8,
        "shuffle": True,
        "num_workers": 0,
        "drop_last": True,
        "dataset": {
            "type": "CocoDetection",
            "img_folder": f"{CLEAN_ROOT}/train",
            "ann_file": f"{CLEAN_ROOT}/train/annotations_for_training.json",
            "return_masks": False,
            "transforms": {
                "type": "Compose",
                "ops": [
                    {"type": "RandomPhotometricDistort", "p": 0.1},
                    {"type": "SanitizeBoundingBoxes", "min_size": 1},
                    {"type": "Resize", "size": [512, 512]},
                    {"type": "ConvertPILImage", "dtype": "float32", "scale": True},
                    {"type": "ConvertBoxes", "fmt": "cxcywh", "normalize": True},
                ],
                "policy": {
                    "name": "stop_epoch",
                    "epoch": [40, 70, 130],
                    "ops": ["Mosaic", "RandomPhotometricDistort", "RandomZoomOut", "RandomIoUCrop"],
                },
            },
        },
        "collate_fn": {
            "type": "BatchImageCollateFunction",
            "base_size": 512,
            "base_size_repeat": 3,
            "stop_epoch": 130,
            "mixup_prob": 0.0,
            "mixup_epochs": [0, 0],
        },
    }
    cfg["val_dataloader"] = {
        "type": "DataLoader",
        "dataset": {
            "type": "CocoDetection",
            "img_folder": f"{CLEAN_ROOT}/val",
            "ann_file": f"{CLEAN_ROOT}/val/annotations_for_training.json",
            "return_masks": False,
            "transforms": {
                "type": "Compose",
                "ops": [
                    {"type": "Resize", "size": [512, 512]},
                    {"type": "ConvertPILImage", "dtype": "float32", "scale": True},
                ],
            },
        },
        "shuffle": False,
        "total_batch_size": 8,
        "num_workers": 0,
        "drop_last": False,
        "collate_fn": {"type": "BatchImageCollateFunction"},
    }
    cfg["epoches"] = 150
    cfg["lrsheduler"] = "flatcosine"
    cfg["lr_gamma"] = 0.05
    cfg["warmup_iter"] = 8000
    cfg["flat_epoch"] = 140
    cfg["no_aug_epoch"] = 20
    cfg["optimizer"] = {
        "type": "AdamW",
        "params": [
            {"params": "^(?=.*backbone)(?!.*norm).*$", "lr": 0.0002},
            {"params": "^(?=.*(?:norm|bn)).*$", "weight_decay": 0.0, "lr": 0.0001},
        ],
        "lr": 0.0002,
        "betas": [0.9, 0.999],
        "weight_decay": 0.0001,
    }
    cfg["clip_max_norm"] = 0.1
    # Uniform freeze policy (explicit in every config):
    # all floating-point parameters trainable; backbone BN statistics already frozen
    # via freeze_norm: True.  No extra modules/params are frozen.
    cfg["freeze"] = {
        "trainable_modules": [],
        "frozen_modules": [],
        "freeze_bn_stats": True,
    }
    return cfg


def write_config(path: Path, cfg: dict, header: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    path.write_text(header.rstrip() + "\n\n" + text, encoding="utf-8")


def build_all():
    specs = []
    # ---- Round 1: core 8-combination ablation (A4) ----
    specs += [
        ("v2_base_seed0", dict(dhf=False, dcca=False, mal=False),
         "M0 baseline (PResNet + HS3 no-DCCA + DFINE decoder + VFL), seed0"),
        ("v2_dhf_seed0", dict(dhf=True, dcca=False, mal=False),
         "M1 DHF only, seed0"),
        ("v2_dcca_seed0", dict(dhf=False, dcca=True, mal=False),
         "M2 DCCA only, seed0"),
        ("v2_mal_seed0", dict(dhf=False, dcca=False, mal=True),
         "M3 MAL only, seed0"),
        ("v2_dhf_dcca_seed0", dict(dhf=True, dcca=True, mal=False),
         "M4 DHF + DCCA, seed0"),
        ("v2_dhf_mal_seed0", dict(dhf=True, dcca=False, mal=True),
         "M5 DHF + MAL, seed0"),
        ("v2_dcca_mal_seed0", dict(dhf=False, dcca=True, mal=True),
         "M6 DCCA + MAL, seed0"),
        ("v2_full_seed0", dict(dhf=True, dcca=True, mal=True),
         "M7 full model (DHF + DCCA + MAL), seed0"),
    ]
    # ---- Round 2: CoordAtt vs DHF attribution controls (A5) ----
    specs += [
        ("v2_coordatt_only_seed0",
         dict(dhf=False, dcca=True, mal=True, coordatt_stages=(4, 5)),
         "C1 CoordAtt-only control on top of DCCA+MAL: PResNet_dense dense_stages=[], "
         "coordatt_stages=[4,5] (matches C0=v2_dcca_mal_seed0 / C3=v2_full_seed0)"),
        ("v2_dhf_nocoordatt_seed0",
         dict(dhf=True, dcca=True, mal=True, dense_use_coordatt=False),
         "C2 DHF without CoordAtt on top of DCCA+MAL: dense_stages=[4,5], dense_use_coordatt=False"),
    ]
    # ---- Round 3: extra seeds for key rows ----
    for seed in (1, 2):
        specs += [
            (f"v2_base_seed{seed}", dict(dhf=False, dcca=False, mal=False),
             f"M0 baseline seed{seed}"),
            (f"v2_dcca_seed{seed}", dict(dhf=False, dcca=True, mal=False),
             f"M2 DCCA only seed{seed}"),
            (f"v2_full_seed{seed}", dict(dhf=True, dcca=True, mal=True),
             f"M7 full model seed{seed}"),
        ]
    # ---- Round 4: MAL gamma sensitivity (B3) on MAL-only config ----
    gamma_specs = [0.5, 1.0, 1.5, 2.5, 3.0]
    for g in gamma_specs:
        tag = str(g).replace(".", "")
        specs.append((
            f"v2_mal_g{tag}_seed0",
            dict(dhf=False, dcca=False, mal=True, gamma=g),
            f"M3 MAL-only gamma={g} sensitivity (gamma=2.0 is v2_mal_seed0)",
        ))
    # ---- Round 5: DCCA ratio sensitivity (B2) on DCCA-only config ----
    for r in (0.10, 0.30):
        tag = str(r).replace(".", "")
        specs.append((
            f"v2_dcca_r{tag}_seed0",
            dict(dhf=False, dcca=True, mal=False, dcca_ratio=(r, r)),
            f"M2 DCCA-only ratio=({r},{r}) sensitivity (default 0.20 is v2_dcca_seed0)",
        ))
    return specs


def main():
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    specs = build_all()
    for run_id, kwargs, desc in specs:
        cfg = base_config(run_id, **kwargs)
        header = (
            f"# {run_id}\n"
            f"# {desc}\n"
            f"# Generated by scripts/make_paper_v2_configs.py (do not edit by hand; regenerate instead).\n"
            f"# Uniform protocol: pretrained=False, clean_split_v2, explicit freeze block below."
        )
        write_config(CONFIG_DIR / f"{run_id}.yml", cfg, header)
    print(f"Wrote {len(specs)} configs to {CONFIG_DIR}")
    for run_id, kwargs, _ in specs:
        print(" -", run_id, kwargs)


if __name__ == "__main__":
    main()
