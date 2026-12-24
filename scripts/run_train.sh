#!/usr/bin/env bash
# Lightweight runner for training with local selective_scan build.
# It sets LD_LIBRARY_PATH so Python can find libtorch (libc10.so) from the conda env
# and adds the selective_scan build dir to PYTHONPATH so the local .so is preferred.
#
# Usage:
#   ./scripts/run_train.sh [--python /path/to/python] [--config <config_path>] [--work-dir <work_dir>] [--epochs N]
# Example:
#   ./scripts/run_train.sh --python /home/wxb/apps/anaconda3/envs/mambavision/bin/python --config VMamba/detection/configs/vssm1/faster_rcnn_vssm_fpn_coco_small_ms_3x.py --work-dir tmp_train_run --epochs 1

set -euo pipefail

# Defaults: try to infer common conda env python if not provided
PYTHON="${1:-}"
while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --python)
      PYTHON="$2"; shift 2;;
    --config)
      CONFIG="$2"; shift 2;;
    --work-dir)
      WORK_DIR="$2"; shift 2;;
    --epochs)
      EPOCHS="$2"; shift 2;;
    --help|-h)
      sed -n '1,200p' "$0"; exit 0;;
    *)
      # pass-through unknown args
      EXTRA_ARGS+=("$1"); shift;;
  esac
done

# reasonable defaults (edit if you use different paths)
: ${PYTHON:=/home/wxb/apps/anaconda3/envs/mambavision/bin/python}
: ${CONFIG:=VMamba/detection/configs/vssm1/faster_rcnn_vssm_fpn_coco_small_ms_3x.py}
: ${WORK_DIR:=/home/wxb/mamba-main/tmp_train_run}
: ${EPOCHS:=1}

TORCH_LIB_DIR="$($PYTHON -c 'import os,sys,torch; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')"
SSM_DIR="$(cd "$(dirname "$0")/../VMamba/kernels/selective_scan" && pwd)"

echo "Using PYTHON: $PYTHON"
echo "Torch lib dir: $TORCH_LIB_DIR"
echo "Selective_scan dir: $SSM_DIR"

export LD_LIBRARY_PATH="$TORCH_LIB_DIR:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$SSM_DIR:${PYTHONPATH:-}"

# Performance note: Do NOT enable CUDA_LAUNCH_BLOCKING in normal runs; use it only for debug.
unset CUDA_LAUNCH_BLOCKING || true

exec "$PYTHON" VMamba/detection/tools/train.py "$CONFIG" --work-dir "$WORK_DIR" --cfg-options train_cfg.max_epochs=$EPOCHS "${EXTRA_ARGS[@]:-}"