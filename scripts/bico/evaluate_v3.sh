#!/bin/bash
# Official generated-sample FID / DINO-FID( FDD ) evaluation for V3.
# Usage:
#   scripts/bico/evaluate_v3.sh <generated_dir> <output_json> [metrics]
# Example:
#   scripts/bico/evaluate_v3.sh experiments/.../gen-50k results/fid50k.json \
#     '[fid50k_full,dinofid50k_full]'
# The real reference is the independent ImageNet validation folder
# `${env.folder_datasets_path}/imagenet_val_flat` (50,000 images), not the
# 100K latent training set.  The first run computes and caches the detector
# statistics under the configured dataset_stats_dir.
set -e
GEN=${1:?generated directory is required}
OUT=${2:?output json path is required}
METRICS=${3:-[fid50k_full,dinofid50k_full]}
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
PYTHON_BIN=env/bin/python
if [ ! -x "$PYTHON_BIN" ]; then PYTHON_BIN=python; fi
CACHE_DIR=$("$PYTHON_BIN" -c "import yaml; print(yaml.safe_load(open('configs/env/user.yaml', encoding='utf-8'))['cache_dir'])")
export TORCH_HOME="$CACHE_DIR/torch"
export HF_HOME="$CACHE_DIR/huggingface"
TORCHRUN=${TORCHRUN:-env/bin/torchrun}
if [ ! -x "$TORCHRUN" ]; then TORCHRUN=torchrun; fi
"$TORCHRUN" --max-restarts=0 --standalone --nproc-per-node=1 scripts/evaluate.py \
  dataset.name=imagenet_val_flat \
  dataset.src='${env.folder_datasets_path}/imagenet_val_flat' \
  dataset.src_val='${env.folder_datasets_path}/imagenet_val_flat' \
  dataset.resolution='[1,256,256]' \
  dataset.label_shape='[1000]' \
  gen_dataset.name=generated \
  gen_dataset.src="$GEN" \
  gen_dataset.src_val=null \
  gen_dataset.resolution='[1,256,256]' \
  gen_dataset.label_shape='[]' \
  metrics="$METRICS" \
  save_path="$OUT" \
  batch_size=4 \
  detector_batch_gpu=64 \
  allow_tf32=false
