#!/usr/bin/env bash
set -euo pipefail

# Configurable directories and HuggingFace repositories.
# Update VDOTPP_HF_REPO once the VDOT++ distilled weights are publicly released.
MODELS_ROOT="${VDOT_MODELS_ROOT:-wan_models}"
CKPT_DIR="${VDOTPP_CKPT_DIR:-checkpoints}"
BENCH_DIR="${UVCBENCH_DIR:-benchmarks/UVCBench}"

VDOTPP_HF_REPO="${VDOTPP_HF_REPO:-yutongwang1012/VDOTpp}"   # Placeholder until public release
VDOT_HF_REPO="${VDOT_HF_REPO:-yutongwang1012/VDOT}"
UVCBENCH_HF_REPO="${UVCBENCH_HF_REPO:-yutongwang1012/UVCBench}"

DO_BASE=0
DO_CKPT=0
DO_BENCH=0

if [[ $# -eq 0 ]]; then
  DO_BASE=1
  DO_CKPT=1
  DO_BENCH=1
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) DO_BASE=1; shift ;;
    --checkpoints) DO_CKPT=1; shift ;;
    --benchmark) DO_BENCH=1; shift ;;
    *)
      echo "Usage: bash scripts/download.sh [--base] [--checkpoints] [--benchmark]"
      exit 1
      ;;
  esac
done

if [[ "$DO_BASE" -eq 1 ]]; then
  mkdir -p "${MODELS_ROOT}"
  for model in Wan2.1-T2V-14B Wan2.1-I2V-14B-480P Wan2.1-VACE-14B; do
    echo "[Base] Downloading Wan-AI/${model} -> ${MODELS_ROOT}/${model}"
    huggingface-cli download "Wan-AI/${model}" --local-dir "${MODELS_ROOT}/${model}"
  done
fi

if [[ "$DO_CKPT" -eq 1 ]]; then
  mkdir -p "${CKPT_DIR}"
  echo "[Weights] Downloading VDOT (${VDOT_HF_REPO}) -> ${CKPT_DIR}/vdot"
  huggingface-cli download "${VDOT_HF_REPO}" --local-dir "${CKPT_DIR}/vdot"
  echo "[Weights] Downloading VDOT++ (${VDOTPP_HF_REPO}) -> ${CKPT_DIR}/vdotpp"
  huggingface-cli download "${VDOTPP_HF_REPO}" --local-dir "${CKPT_DIR}/vdotpp"
fi

if [[ "$DO_BENCH" -eq 1 ]]; then
  mkdir -p "${BENCH_DIR}"
  echo "[Benchmark] Downloading UVCBench (${UVCBENCH_HF_REPO}) -> ${BENCH_DIR}"
  huggingface-cli download --repo-type dataset "${UVCBENCH_HF_REPO}" --local-dir "${BENCH_DIR}"
fi
