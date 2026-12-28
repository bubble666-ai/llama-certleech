#!/usr/bin/env bash
set -euo pipefail

# Build llama-certleech (v1.0) natively on Linux with NVIDIA CUDA.
# Usage:
#   ./scripts/build_cuda.sh               # auto-detects native GPU arch (or override CUDA_ARCHES="75;86;89;120")
#   CUDA_ARCHES="75;80;86;89;90;120" ./scripts/build_cuda.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
LLAMA_DIR="${ROOT_DIR}/llama.cpp"
LLAMA_COMMIT="9c6a37dab2ee86d34a054ec69a984fc26c108d56"
CUDA_ARCHES="${CUDA_ARCHES:-native}"

if [ ! -d "${LLAMA_DIR}/.git" ]; then
  mkdir -p "${LLAMA_DIR}"
  git -C "${LLAMA_DIR}" init -q
  git -C "${LLAMA_DIR}" remote add origin https://github.com/ggml-org/llama.cpp.git
  git -C "${LLAMA_DIR}" fetch --depth 1 origin "${LLAMA_COMMIT}"
  git -C "${LLAMA_DIR}" checkout -q FETCH_HEAD
fi

python3 "${ROOT_DIR}/patches/apply_certleech_patch_v2.py" "${LLAMA_DIR}"

cmake -S "${LLAMA_DIR}" -B "${LLAMA_DIR}/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_RPATH='$ORIGIN' \
  -DCMAKE_BUILD_RPATH='$ORIGIN' \
  -DGGML_NATIVE=OFF \
  -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHES}" \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  -DGGML_CUDA_FA_QUANTS="f16-f16;q8_0-q8_0;q4_0-q4_0" \
  -DGGML_CUDA_GRAPHS=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_CURL=OFF

cmake --build "${LLAMA_DIR}/build" \
  --target llama llama-server llama-cli llama-completion llama-bench llama-perplexity -j "$(nproc)"

echo "[OK] Binaries built in ${LLAMA_DIR}/build/bin"
ls -lh "${LLAMA_DIR}/build/bin"
