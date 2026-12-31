#!/usr/bin/env bash
set -euo pipefail

MODELS_ROOT="${VDOT_MODELS_ROOT:-wan_models}"
CKPT_PATH="${CKPT_PATH:-checkpoints/vdotpp/i2v_14b/model.pt}"
TEST_JSON="${TEST_JSON:-examples/i2v.json}"
IMAGE_DIR="${IMAGE_DIR:-examples}"
SAVE_DIR="${SAVE_DIR:-outputs/infer_i2v}"

python -m vdotpp infer --task i2v --models-root "${MODELS_ROOT}" -- \
  --checkpoint_path "${CKPT_PATH}" \
  --test_set_json "${TEST_JSON}" \
  --image_dir "${IMAGE_DIR}" \
  --save_dir "${SAVE_DIR}" \
  "$@"
