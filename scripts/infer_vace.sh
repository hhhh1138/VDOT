#!/usr/bin/env bash
set -euo pipefail

MODELS_ROOT="${VDOT_MODELS_ROOT:-wan_models}"
CKPT_PATH="${CKPT_PATH:-checkpoints/vdotpp/vace_14b/model.pt}"
BENCH_JSON="${BENCH_JSON:-examples/vace.jsonl}"
DATA_DIR="${DATA_DIR:-examples}"
SAVE_DIR="${SAVE_DIR:-outputs/infer_vace}"

python -m vdotpp infer --task vace --models-root "${MODELS_ROOT}" -- \
  --checkpoint_path "${CKPT_PATH}" \
  --bench_json "${BENCH_JSON}" \
  --data_dir "${DATA_DIR}" \
  --save_dir "${SAVE_DIR}" \
  "$@"
