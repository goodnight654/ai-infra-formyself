#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${SGLANG_PYTHON:-${ROOT_DIR}/.venv-sglang/bin/python}"
MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-infra-qwen}"
TP="${TP:-1}"
PORT="${PORT:-30000}"
DTYPE="${DTYPE:-bfloat16}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-8192}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.8}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
HF_HOME="${HF_HOME:-${ROOT_DIR}/.cache/huggingface}"

if [[ ! -x "${PYTHON}" ]]; then
  echo "SGLang environment not found: ${PYTHON}" >&2
  exit 1
fi

export PATH="$(dirname "${PYTHON}"):${PATH}"
export CUDA_VISIBLE_DEVICES HF_HOME
export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost}"
export no_proxy="${no_proxy:-127.0.0.1,localhost}"
if (( TP > 1 )); then
  export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
fi

# ADS injects an incompatible libcrypto into LD_LIBRARY_PATH on this host.
unset LD_LIBRARY_PATH

echo "Starting SGLang model=${MODEL} served_name=${SERVED_MODEL_NAME} tp=${TP} port=${PORT}"
exec "${PYTHON}" -m sglang.launch_server \
  --model-path "${MODEL}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --tp-size "${TP}" \
  --dtype "${DTYPE}" \
  --context-length "${CONTEXT_LENGTH}" \
  --mem-fraction-static "${MEM_FRACTION_STATIC}"
