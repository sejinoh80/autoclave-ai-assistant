#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BINARY="$BASE_DIR/llama.cpp/build/bin/llama-server"
MODEL="$BASE_DIR/models/Qwen3.5-0.8B-Q4_K_M.gguf"

exec "$BINARY" \
  -m "$MODEL" \
  --port 8080 \
  -t 4 \
  -c 4096 \
  -np 1 \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --cache-reuse 256 \
  --repeat-penalty 1.1 \
  --repeat-last-n 256 \
  --dry-multiplier 0.8 \
  --dry-allowed-length 2 \
  --reasoning off
