#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
LOG_DIR="$ROOT_DIR/logs"
mkdir -p "$LOG_DIR"

SESSION_NAME="${SESSION_NAME:-dg_hparam_$(date +%Y%m%d_%H%M%S)}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-scMRDR}"
GPU_BMMC="${GPU_BMMC:-0}"
GPU_MUTO="${GPU_MUTO:-1}"
GPU_YAO="${GPU_YAO:-2}"

BMMC_SCRIPT="train_scripts/SAPG/hparams/train_bmmc_best.py"
MUTO_SCRIPT="train_scripts/SAPG/hparams/train_muto_best.py"
YAO_SCRIPT="train_scripts/SAPG/hparams/train_yao_best.py"

timestamp="$(date +%Y%m%d_%H%M%S)"
BMMC_LOG="$LOG_DIR/bmmc_${timestamp}.log"
MUTO_LOG="$LOG_DIR/muto_${timestamp}.log"
YAO_LOG="$LOG_DIR/yao_${timestamp}.log"

run_cmd() {
  local gpu="$1"
  local script="$2"
  local log="$3"
  local start_msg="[launcher] start gpu=$gpu script=$script"
  printf "cd %q && mkdir -p /tmp/numba_cache /tmp/mplconfig /tmp/fontconfig /tmp/xdg-cache && export PYTHONPATH=%q && export CUDA_VISIBLE_DEVICES=%q && export NUMBA_CACHE_DIR=/tmp/numba_cache && export MPLCONFIGDIR=/tmp/mplconfig && export XDG_CACHE_HOME=/tmp/xdg-cache && export FONTCONFIG_PATH=/tmp/fontconfig && export FONTCONFIG_FILE=/etc/fonts/fonts.conf && export PYTHONUNBUFFERED=1 && printf %q | tee -a %q && conda run -n %q python -u %q 2>&1 | tee -a %q\n" \
    "$ROOT_DIR" "$ROOT_DIR" "$gpu" "$start_msg" "$log" "$CONDA_ENV_NAME" "$script" "$log"
}

tmux new-session -d -s "$SESSION_NAME" -n bmmc "$(run_cmd "$GPU_BMMC" "$BMMC_SCRIPT" "$BMMC_LOG")"
tmux new-window -t "$SESSION_NAME" -n muto "$(run_cmd "$GPU_MUTO" "$MUTO_SCRIPT" "$MUTO_LOG")"
tmux new-window -t "$SESSION_NAME" -n yao "$(run_cmd "$GPU_YAO" "$YAO_SCRIPT" "$YAO_LOG")"

echo "Started tmux session: $SESSION_NAME"
echo "BMMC log: $BMMC_LOG"
echo "Muto log: $MUTO_LOG"
echo "Yao log:  $YAO_LOG"
echo "Attach with: tmux attach -t $SESSION_NAME"
