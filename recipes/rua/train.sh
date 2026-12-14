#!/usr/bin/env bash
# Standalone entry point. No cluster paths or pre-existing experiment required.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
: "${TRAIN_GPU:?set TRAIN_GPU}" "${POLICY_GPU:?set POLICY_GPU}" "${MODEL:?set MODEL}" "${OUT:?set OUT}"
export AREAL_SPMD_MODE=1 CUDA_VISIBLE_DEVICES="$TRAIN_GPU"
python_bin="${PYTHON:-python}"
exec "$python_bin" -m torch.distributed.run --standalone --nproc-per-node 1 \
  --module roboareal.trainer --model "$MODEL" --output "$OUT" \
  --environment recipes.rua.learning:DecisionGroups \
  --backend-options "configs/rua-${VARIANT:-fixed}.json" \
  --policy-gpu "$POLICY_GPU" --render-gpus "$POLICY_GPU" "$TRAIN_GPU" \
  --maniskill-python "${MANISKILL_PYTHON:-$(command -v "$python_bin")}" "$@"
