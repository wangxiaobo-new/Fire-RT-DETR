#!/usr/bin/env python3
"""Post-training evaluation driver for paper_v2 runs.

For each completed run (from registry.csv / queue.yaml):
  1. Resolve the val-selected checkpoint:
       - if best_epoch >= final-stage start (130) and best_stg2.pth exists -> best_stg2.pth
       - else best_stg1.pth (fallback best_stg2.pth)
  2. Run tools/eval_unified.py on val (model-selection sanity, can redo) and on test
     (final one-shot, refuses overwrite unless --force) writing
       experiments/runs/<run_id>/eval_val.json / eval_test.json
       (+ predictions json for diagnostics).
  3. Write a summary table revision/paper_v2_results.csv with best val metrics
     (from training log) + unified val/test metrics + params.

NOTE: do not run while a training process is using the GPU (single 12GB RTX 5070).
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
EVAL = REPO_ROOT / "tools" / "eval_unified.py"


def load_registry():
    import csv as _csv
    p = REPO_ROOT / "experiments" / "registry.csv"
    rows = {}
    if p.exists():
        with p.open(encoding="utf-8") as f:
            for r in _csv.DictReader(f):
                rows[r["run_id"]] = r
    return rows


def resolve_checkpoint(run_id: str, out_dir: Path, best_epoch):
    if best_epoch is not None and int(best_epoch) >= 130:
        ck = out_dir / "best_stg2.pth"
        if ck.exists():
            return ck, "best_stg2 (final stage, epoch>=130)"
    ck = out_dir / "best_stg1.pth"
    if ck.exists():
        return ck, "best_stg1 (pre-final-stage best)"
    ck = out_dir / "best_stg2.pth"
    if ck.exists():
        return ck, "best_stg2 (fallback)"
    return None, "missing"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None, help="run ids (default: all done paper_v2 runs)")
    ap.add_argument("--force", action="store_true", help="Re-run test evaluation even if output exists")
    ap.add_argument("--skip-test", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    reg = load_registry()
    rows = []
    for run_id, row in sorted(reg.items()):
        if not run_id.startswith("v2_"):
            continue
        if args.runs and run_id not in args.runs:
            continue
        if row.get("status") != "done":
            print(f"[skip] {run_id}: status={row.get('status')}")
            continue
        out_dir = REPO_ROOT / row["output_dir"]
        run_dir = REPO_ROOT / "experiments" / "runs" / run_id
        res = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        best_epoch = res.get("best_epoch")
        ck, why = resolve_checkpoint(run_id, out_dir, best_epoch)
        if ck is None:
            print(f"[skip] {run_id}: no checkpoint found in {out_dir}")
            continue
        cfg = row["config"]
        print(f"[eval] {run_id}: checkpoint={ck.name} ({why}), best_epoch={best_epoch}")

        for split in (["val"] if args.skip_test else ["val", "test"]):
            out_json = run_dir / f"eval_{split}.json"
            pred_json = run_dir / f"pred_{split}.json"
            if split == "test" and out_json.exists() and not args.force:
                print(f"  [skip] {run_id} test already evaluated ({out_json})")
                continue
            cmd = [
                PY, "-u", str(EVAL),
                "-c", cfg,
                "-k", str(ck),
                "--split", split,
                "--output", str(out_json.relative_to(REPO_ROOT)),
                "--save-predictions", str(pred_json.relative_to(REPO_ROOT)),
                "--device", args.device,
                "--notes", f"post-train eval for {run_id}; {why}",
            ]
            if split == "test" and args.force:
                cmd.append("--force")
            print("  $", " ".join(cmd))
            subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
        rows.append((run_id, row, res, ck, why, run_dir))

    # summary CSV
    summary_path = REPO_ROOT / "revision" / "paper_v2_results.csv"
    fields = [
        "run_id", "config", "seed", "best_epoch", "checkpoint",
        "best_val_AP", "best_val_AP50", "best_val_AP75", "best_val_AR100",
        "n_parameters", "eval_val_AP", "eval_test_AP", "eval_test_AP50", "eval_test_AP75",
        "eval_test_AR50", "eval_test_AR100", "eval_test_APs", "eval_test_APm", "eval_test_APl",
        "test_P", "test_R", "test_F1@conf", "test_conf_threshold",
    ]
    out_rows = []
    # read all existing result files (including runs not selected now)
    for run_id, row in sorted(reg.items()):
        if not run_id.startswith("v2_"):
            continue
        run_dir = REPO_ROOT / "experiments" / "runs" / run_id
        res_p = run_dir / "result.json"
        if not res_p.exists():
            continue
        res = json.loads(res_p.read_text(encoding="utf-8"))
        ev = {}
        for split in ("val", "test"):
            p = run_dir / f"eval_{split}.json"
            if p.exists():
                ev[split] = json.loads(p.read_text(encoding="utf-8"))
        ck_name = ""
        ev_test = ev.get("test", {})
        ev_val = ev.get("val", {})
        prf = ev_test.get("prf_at_conf", {})
        cm = ev_test.get("coco_metrics", {})
        out_rows.append({
            "run_id": run_id,
            "config": row.get("config", ""),
            "seed": row.get("seed", ""),
            "best_epoch": res.get("best_epoch", ""),
            "checkpoint": ev_test.get("checkpoint", {}).get("checkpoint_path", "") or ev_val.get("checkpoint", {}).get("checkpoint_path", ""),
            "best_val_AP": res.get("best_val_AP", ""),
            "best_val_AP50": res.get("best_val_AP50", ""),
            "best_val_AP75": res.get("best_val_AP75", ""),
            "best_val_AR100": res.get("best_val_AR100", ""),
            "n_parameters": res.get("n_parameters", ""),
            "eval_val_AP": ev_val.get("coco_metrics", {}).get("AP", ""),
            "eval_test_AP": cm.get("AP", ""),
            "eval_test_AP50": cm.get("AP50", ""),
            "eval_test_AP75": cm.get("AP75", ""),
            "eval_test_AR50": cm.get("AR50", ""),
            "eval_test_AR100": cm.get("AR100", ""),
            "eval_test_APs": cm.get("APs", ""),
            "eval_test_APm": cm.get("APm", ""),
            "eval_test_APl": cm.get("APl", ""),
            "test_P": prf.get("precision", ""),
            "test_R": prf.get("recall", ""),
            "test_F1@conf": prf.get("f1", ""),
            "test_conf_threshold": prf.get("conf_threshold", ""),
        })
    if out_rows:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in out_rows:
                w.writerow(r)
        print(f"Wrote summary table: {summary_path} ({len(out_rows)} runs)")


if __name__ == "__main__":
    main()
