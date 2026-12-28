#!/usr/bin/env bash
# Multi-GPU full-parameter RUA RL with in-memory XCCL weight publication.
# Example:
#   TRAIN_GPUS=0,2,3,5 POLICY_GPU=7 RENDER_GPUS="0 2 3 5" \
#   MODEL=/models/Qwen3.5-9B MANISKILL_PYTHON=/path/to/maniskill/bin/python \
#   OUT=runs/full-9b STEPS=3 bash recipes/rua/train_full.sh
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
: "${MODEL:?set MODEL}" "${OUT:?set OUT}" "${TRAIN_GPUS:?set TRAIN_GPUS}" "${POLICY_GPU:?set POLICY_GPU}" "${MANISKILL_PYTHON:?set MANISKILL_PYTHON}"
: "${RENDER_GPUS:?set RENDER_GPUS (space-separated slot GPUs)}"
export AREAL_SPMD_MODE=1 CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
python_bin="${PYTHON:-python}"
nproc="$(awk -F, '{print NF}' <<< "$TRAIN_GPUS")"
source_run="${SOURCE_RUN:-$OUT/source}"
if [ ! -f "$source_run/run.json" ]; then
  prep_args=(--model "$MODEL" --source-run "$source_run"
    --backend-options "${BACKEND_OPTIONS:-configs/rua-runtime.json}"
    --maniskill-python "$MANISKILL_PYTHON" --lr "${LR:-2e-6}" --steps "${STEPS:-3}"
    --group-size "${GROUP_SIZE:-4}" --turn-limit "${TURN_LIMIT:-2}"
    --max-groups "${MAX_GROUPS:-48}" --max-model-len "${MAX_MODEL_LEN:-4096}")
  [ -n "${WORKER_HOST:-}" ] && prep_args+=(--worker-host "$WORKER_HOST")
  [ -n "${WORKER_ROOT:-}" ] && prep_args+=(--worker-root "$WORKER_ROOT")
  "$python_bin" -m torch.distributed.run --standalone --nproc-per-node "$nproc" \
    --module recipes.rua.prepare_full "${prep_args[@]}"
fi
exec "$python_bin" -m torch.distributed.run --standalone --nproc-per-node "$nproc" \
  --module roboareal.trainer.scaling --source-run "$source_run" --output "$OUT" \
  --train-config "${TRAIN_CONFIG:-configs/train-full.json}" --steps "${STEPS:-3}" \
  --serve-gpus "$POLICY_GPU" --render-gpus $RENDER_GPUS --port "${PORT:-29560}" \
  --memory-fraction "${MEMORY_FRACTION:-0.34}" --chunked-mem-mb "${CHUNK_MB:-1024}"
