#!/usr/bin/env bash
set -euo pipefail

MODELS_ROOT="${VDOT_MODELS_ROOT:-wan_models}"
CKPT_PATH="${CKPT_PATH:-checkpoints/vdotpp/T2V/vdotpp.pt}"
PROMPT_PATH="${PROMPT_PATH:-examples/prompts.txt}"
SAVE_DIR="${SAVE_DIR:-outputs/infer_t2v}"

python -m vdotpp infer --task t2v --models-root "${MODELS_ROOT}" -- \
  --checkpoint_path "${CKPT_PATH}" \
  --prompt_path "${PROMPT_PATH}" \
  --save_dir "${SAVE_DIR}" \
  "$@"
