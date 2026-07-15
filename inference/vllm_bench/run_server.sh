#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VLLM_BIN="${VLLM_BIN:-${ROOT_DIR}/.venv-vllm/bin/vllm}"
MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-infra-qwen}"
TP="${TP:-1}"
PP="${PP:-1}"
DP="${DP:-1}"
PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
DTYPE="${DTYPE:-bfloat16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.80}"
QUANTIZATION="${QUANTIZATION:-}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}"
ENABLE_EXPERT_PARALLEL="${ENABLE_EXPERT_PARALLEL:-0}"
LOCAL_TP_FALLBACK="${LOCAL_TP_FALLBACK:-1}"
ASYNC_SCHEDULING="${ASYNC_SCHEDULING:-auto}"
SPECULATIVE_CONFIG="${SPECULATIVE_CONFIG:-}"
API_KEY="${API_KEY:-}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
HF_HOME="${HF_HOME:-${ROOT_DIR}/.cache/huggingface}"

if [[ ! -x "${VLLM_BIN}" ]]; then
  echo "vLLM executable not found: ${VLLM_BIN}" >&2
  echo "Create the isolated inference environment described in README.md first." >&2
  exit 1
fi

# Calling an executable by absolute path does not activate its virtualenv.
# FlashInfer JIT invokes `ninja` by name, so make the sibling bin directory visible.
export PATH="$(dirname "${VLLM_BIN}"):${PATH}"

if (( TP > 1 )) && [[ "${LOCAL_TP_FALLBACK}" == "1" ]]; then
  # This host's direct P2P/custom-all-reduce path hangs. Keep the verified
  # fallback as the local default, but allow real NVLink/IB deployments to opt out.
  export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
  TP_ARGS=(--disable-custom-all-reduce)
else
  TP_ARGS=()
fi
if [[ -n "${QUANTIZATION}" && "${QUANTIZATION}" != "none" ]]; then
  QUANT_ARGS=(--quantization "${QUANTIZATION}")
else
  QUANT_ARGS=()
fi
if [[ "${ENABLE_PREFIX_CACHING}" == "1" ]]; then
  PREFIX_ARGS=(--enable-prefix-caching)
else
  PREFIX_ARGS=(--no-enable-prefix-caching)
fi
if [[ "${ENABLE_EXPERT_PARALLEL}" == "1" ]]; then
  EP_ARGS=(--enable-expert-parallel)
else
  EP_ARGS=()
fi
case "${ASYNC_SCHEDULING}" in
  auto) ASYNC_ARGS=() ;;
  1|on|true) ASYNC_ARGS=(--async-scheduling) ;;
  0|off|false) ASYNC_ARGS=(--no-async-scheduling) ;;
  *)
    echo "ASYNC_SCHEDULING must be auto, on/1/true, or off/0/false" >&2
    exit 2
    ;;
esac
if [[ -n "${SPECULATIVE_CONFIG}" ]]; then
  SPECULATIVE_ARGS=(--speculative-config "${SPECULATIVE_CONFIG}")
else
  SPECULATIVE_ARGS=()
fi
if [[ -n "${API_KEY}" ]]; then
  AUTH_ARGS=(--api-key "${API_KEY}")
else
  AUTH_ARGS=()
fi
export CUDA_VISIBLE_DEVICES HF_HOME
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
# Greedy benchmarks do not need FlashInfer's top-k/top-p sampler. Disabling it
# avoids a large per-rank JIT build on first startup; attention remains fused.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

echo "Starting vLLM model=${MODEL} served_name=${SERVED_MODEL_NAME} tp=${TP} pp=${PP} dp=${DP} ep=${ENABLE_EXPERT_PARALLEL} async=${ASYNC_SCHEDULING} host=${HOST} port=${PORT}"
exec "${VLLM_BIN}" serve "${MODEL}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --tensor-parallel-size "${TP}" \
  --pipeline-parallel-size "${PP}" \
  --data-parallel-size "${DP}" \
  --dtype "${DTYPE}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --no-enable-log-requests \
  "${TP_ARGS[@]}" \
  "${QUANT_ARGS[@]}" \
  "${PREFIX_ARGS[@]}" \
  "${EP_ARGS[@]}" \
  "${ASYNC_ARGS[@]}" \
  "${SPECULATIVE_ARGS[@]}" \
  "${AUTH_ARGS[@]}"
