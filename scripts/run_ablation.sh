#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONDA_ENV="${CONDA_ENV:-lsnet2}"
DATA_PATH="${DATA_PATH:-/home/lisiyu/Projects/LSnet/dataset/imagenet-100}"
DATA_SET="${DATA_SET:-IMNET}"
OUTPUT_ROOT="${OUTPUT_ROOT:-checkpoints/imagenet100_ablation}"
RUN_LOG_ROOT="${RUN_LOG_ROOT:-logs/imagenet100_ablation}"
PROJECT="${PROJECT:-lsnet_imagenet100_ablation}"

CUDA_DEVICES="${CUDA_DEVICES:-0,1}"
NPROC="${NPROC:-2}"
MASTER_PORT="${MASTER_PORT:-29510}"

INPUT_SIZE="${INPUT_SIZE:-224}"
BATCH_SIZE="${BATCH_SIZE:-256}"
EPOCHS="${EPOCHS:-100}"
SCHED_EPOCHS="${SCHED_EPOCHS:-}"
SEED="${SEED:-0}"
NUM_WORKERS="${NUM_WORKERS:-10}"
LR="${LR:-0.0005}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.025}"

# ImageNet-100 baseline has already been trained in:
# checkpoints/lsnet_t/2026_05_19_16_41_39
# Set INCLUDE_BASELINE=1 if you want to rerun it under OUTPUT_ROOT.
INCLUDE_BASELINE="${INCLUDE_BASELINE:-0}"

if [[ "$INCLUDE_BASELINE" == "1" ]]; then
  MODELS="${MODELS:-lsnet_t lsnet_t_meta_stage34}"
else
  MODELS="${MODELS:-lsnet_t_meta_stage34}"
fi

mkdir -p "$OUTPUT_ROOT" "$RUN_LOG_ROOT"

echo "Root: $ROOT_DIR"
echo "Conda env: $CONDA_ENV"
echo "Data: $DATA_PATH"
echo "Output root: $OUTPUT_ROOT"
echo "Models: $MODELS"
echo "CUDA_VISIBLE_DEVICES=$CUDA_DEVICES"
echo "NPROC=$NPROC, BATCH_SIZE=$BATCH_SIZE, EPOCHS=$EPOCHS, LR=$LR, SEED=$SEED"
if [[ -n "$SCHED_EPOCHS" ]]; then
  echo "SCHED_EPOCHS=$SCHED_EPOCHS"
fi

conda run -n "$CONDA_ENV" python verify_rep_fuse.py --device cuda --atol 1e-5

for MODEL in $MODELS; do
  EXTRA_ARGS=()
  if [[ -n "$SCHED_EPOCHS" ]]; then
    EXTRA_ARGS+=(--sched-epochs "$SCHED_EPOCHS")
  fi

  LOG_FILE="$RUN_LOG_ROOT/${MODEL}_$(date +%Y%m%d_%H%M%S).log"
  echo "[$(date '+%F %T')] Starting $MODEL"
  echo "Log: $LOG_FILE"

  WANDB_MODE=offline CUDA_VISIBLE_DEVICES="$CUDA_DEVICES" conda run -n "$CONDA_ENV" \
    torchrun \
      --nproc_per_node="$NPROC" \
      --master_port="$MASTER_PORT" \
      main.py \
      --model "$MODEL" \
      --data-set "$DATA_SET" \
      --data-path "$DATA_PATH" \
      --input-size "$INPUT_SIZE" \
      --batch-size "$BATCH_SIZE" \
      --epochs "$EPOCHS" \
      "${EXTRA_ARGS[@]}" \
      --lr "$LR" \
      --seed "$SEED" \
      --num_workers "$NUM_WORKERS" \
      --weight-decay "$WEIGHT_DECAY" \
      --output_dir "$OUTPUT_ROOT" \
      --project "$PROJECT" \
      --dist-eval \
    2>&1 | tee "$LOG_FILE"

  echo "[$(date '+%F %T')] Finished $MODEL"
done

echo "[$(date '+%F %T')] All requested ablation runs finished."
