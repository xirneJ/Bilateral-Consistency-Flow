#!/usr/bin/env bash
# Fixed-seed FID/FDD evaluation at every retained snapshot of one experiment.
# Usage: scripts/bico/eval_checkpoint_trend.sh EXPERIMENT_DIR TAU_ROUTE [PREFIX] [SNAPSHOT_GLOB]
# Set DRY_RUN=1 to print the planned commands without touching the GPU.
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 EXPERIMENT_DIR TAU_ROUTE [PREFIX] [SNAPSHOT_GLOB]" >&2
  exit 2
fi

EXP_DIR=$(cd "$1" && pwd)
TAU_ROUTE=$2
PREFIX=${3:-$(basename "$EXP_DIR")}
SNAPSHOT_GLOB=${4:-bico-snapshot-*.pt}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
BASE=$ROOT/experiments/bico/v3-stage2-25k-eval

export CUDA_VISIBLE_DEVICES=0
export TORCH_HOME=/data/qiangchen/BAF/.cache/torch
export HF_HOME=/data/qiangchen/BAF/.cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH=$ROOT

mapfile -t SNAPS < <(find "$EXP_DIR/output" -maxdepth 1 -type f -name "$SNAPSHOT_GLOB" | sort -V)
if [ "${#SNAPS[@]}" -eq 0 ]; then
  echo "No bico-snapshot-*.pt files under $EXP_DIR/output" >&2
  exit 1
fi

echo "TREND_START $(date -Is) exp=$EXP_DIR tau=$TAU_ROUTE prefix=$PREFIX snapshots=${#SNAPS[@]}"
for SNAP in "${SNAPS[@]}"; do
  SBASE=$(basename "$SNAP" .pt)
  for NFE in 1 2; do
    OUT="$BASE/trend-${PREFIX}-${SBASE}-${NFE}step-10k"
    META="$BASE/trend-${PREFIX}-${SBASE}-${NFE}step-10k-fidfdd.json"
    IMG_COUNT=0
    if [ -d "$OUT" ]; then
      IMG_COUNT=$(find "$OUT" -maxdepth 1 -type f -name '*.png' | wc -l)
    fi
    if [ -f "$META" ] && [ "$IMG_COUNT" -eq 10000 ]; then
      echo "SKIP $SBASE NFE=$NFE (already complete)"
      continue
    fi
    if [ "$NFE" -eq 1 ]; then STEPS='[1.0,0.0]'; else STEPS='[1.0,0.1,0.0]'; fi
    echo "--- generate $SBASE NFE=$NFE $(date -Is) ---"
    if [ "${DRY_RUN:-0}" = "1" ]; then
      echo "DRY_RUN generate $OUT NFE=$NFE tau=$TAU_ROUTE steps=$STEPS"
      continue
    fi
    rm -rf "$OUT"
    if ! "$ROOT/env/bin/torchrun" --max-restarts=0 --standalone --nproc-per-node=1 "$ROOT/scripts/generate.py" \
      bico_inference.enabled=true \
      bico_inference.snapshot_path="$SNAP" \
      bico_inference.tau_route="$TAU_ROUTE" \
      bico_inference.use_ema=true \
      output_dir="$OUT" \
      seeds=0-9999 batch_size=32 \
      sampling=recflow sampling.sigma_noise=1 sampling.num_steps=$NFE \
      sampling.enable_trajectory_sampling=true \
      sampling.custom_t_steps="$STEPS" \
      hydra.run.dir="$OUT/.hydra" hydra.output_subdir=null; then
      echo "ERROR generation failed for $SBASE NFE=$NFE"
      continue
    fi
    NIMG=$(find "$OUT" -maxdepth 1 -type f -name '*.png' | wc -l)
    echo "--- generated $SBASE NFE=$NFE images=$NIMG ---"
    if [ "$NIMG" -ne 10000 ]; then
      echo "ERROR image count for $SBASE NFE=$NFE"
      continue
    fi
    cat "$OUT/bico_nfe.json" 2>/dev/null || true
    echo
    if ! bash "$ROOT/scripts/bico/evaluate_v3.sh" "$OUT" "$META" '[fid10k_full,dinofid10k_full]'; then
      echo "ERROR evaluation failed for $SBASE NFE=$NFE"
      continue
    fi
    echo "--- done $SBASE NFE=$NFE $(date -Is) ---"
    cat "$META" 2>/dev/null || true
    echo
  done
done
echo "TREND_DONE $(date -Is)"
