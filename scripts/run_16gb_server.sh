#!/usr/bin/env bash
set -euo pipefail

# One-command launcher for Qwen4-35B-A3B-CertLeech-P1E-V2 on a single 16 GiB NVIDIA GPU.
# Usage:
#   ./run_16gb_server.sh /path/to/Qwen4-35B-A3B-CertLeech-P1E-V2-Q4PLE-Q8Dense.gguf
#   CTX=131072 KV=q8_0 ./run_16gb_server.sh /path/to/model.gguf

MODEL_PATH="${1:?Provide path to Qwen4-35B-A3B-CertLeech-P1E-V2-Q4PLE-Q8Dense.gguf}"
BIN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ ! -x "${BIN_DIR}/llama-server" ] && [ -x "${BIN_DIR}/../llama.cpp/build/bin/llama-server" ]; then
  BIN_DIR="${BIN_DIR}/../llama.cpp/build/bin"
fi

CTX="${CTX:-8192}"
KV="${KV:-f16}"
PORT="${PORT:-8080}"
HOST="${HOST:-127.0.0.1}"

EXTRA_KV=()
if [ "${KV}" != "f16" ]; then
  EXTRA_KV=(-ctk "${KV}" -ctv "${KV}")
fi

export LD_LIBRARY_PATH="${BIN_DIR}:${LD_LIBRARY_PATH:-}"
exec "${BIN_DIR}/llama-server" \
  -m "${MODEL_PATH}" \
  -ngl 999 \
  -sm none \
  -fa on \
  -ot per_layer_token_embd=CPU \
  --load-mode none \
  --lazy-mode off \
  -c "${CTX}" \
  "${EXTRA_KV[@]}" \
  --host "${HOST}" \
  --port "${PORT}"
