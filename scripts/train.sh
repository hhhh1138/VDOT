#!/usr/bin/env bash
set -euo pipefail

# Unified training launcher for VDOT++ (method=vdotpp) and VDOT (method=vdot).
TASK="${TASK:-t2v}"               # t2v | i2v | vace
METHOD="${METHOD:-vdotpp}"        # vdotpp (asymmetric UOT + L1) | vdot (balanced OT + squared L2)
NPROC="${NPROC:-4}"
MODELS_ROOT="${VDOT_MODELS_ROOT:-wan_models}"
DATA_INDEX="${DATA_INDEX:-data/train.json}"
DATA_ROOT="${DATA_ROOT:-data}"
GT_ROOT="${GT_ROOT:-data/gt}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/${METHOD}_${TASK}}"

EXTRA_DATA_ARGS=(--data-index "${DATA_INDEX}")
if [[ "${TASK}" == "vace" ]]; then
  EXTRA_DATA_ARGS+=(--gt-root "${GT_ROOT}")
else
  EXTRA_DATA_ARGS+=(--data-root "${DATA_ROOT}")
fi

python -m vdotpp train \
  --task "${TASK}" \
  --method "${METHOD}" \
  --nproc "${NPROC}" \
  --models-root "${MODELS_ROOT}" \
  "${EXTRA_DATA_ARGS[@]}" \
  --output "${OUTPUT_DIR}" \
  "$@"
