#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE_DIR="${ROOT_DIR}/third_party/nccl-tests"
PREFIX_DIR="${ROOT_DIR}/third_party/nccl-prefix"
UPSTREAM_COMMIT="${NCCL_TESTS_COMMIT:-a0b82b2260cf5152b9f8c061bbf7eaf0ba096432}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
NCCL_PACKAGE_ROOT="${NCCL_PACKAGE_ROOT:-${ROOT_DIR}/../.venv-vllm/lib/python3.13/site-packages/nvidia/nccl}"

if [[ ! -d "${SOURCE_DIR}/.git" ]]; then
  git clone https://github.com/NVIDIA/nccl-tests.git "${SOURCE_DIR}"
fi

git -C "${SOURCE_DIR}" fetch --depth 1 origin "${UPSTREAM_COMMIT}"
git -C "${SOURCE_DIR}" checkout --detach "${UPSTREAM_COMMIT}"

rm -rf "${PREFIX_DIR}"
mkdir -p "${PREFIX_DIR}/lib"
ln -s "${NCCL_PACKAGE_ROOT}/include" "${PREFIX_DIR}/include"
ln -s "${NCCL_PACKAGE_ROOT}/lib/libnccl.so.2" "${PREFIX_DIR}/lib/libnccl.so"
ln -s "${NCCL_PACKAGE_ROOT}/lib/libnccl.so.2" "${PREFIX_DIR}/lib/libnccl.so.2"

env -u LD_LIBRARY_PATH make -C "${SOURCE_DIR}" clean
env -u LD_LIBRARY_PATH make -C "${SOURCE_DIR}" -j"${BUILD_JOBS:-4}" \
  CUDA_HOME="${CUDA_HOME}" \
  NCCL_HOME="${PREFIX_DIR}"

echo "built nccl-tests commit $(git -C "${SOURCE_DIR}" rev-parse HEAD)"

