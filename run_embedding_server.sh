#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BINARY="$BASE_DIR/llama.cpp/build/bin/llama-server"
MODEL="$BASE_DIR/models/embeddinggemma-300m-Q4_K_M.gguf"

exec "$BINARY" \
  -m "$MODEL" \
  --port 8081 \
  --host "${LLAMA_HOST:-0.0.0.0}" \
  -t 4 \
  -c 2048 \
  -b 2048 \
  -ub 2048 \
  --embedding \
  --pooling mean

# -b/-ub must cover the longest single chunk. llama-server rejects any input
# larger than the physical batch (default 512 tokens) outright, and the
# structure-aware chunker deliberately keeps whole tables and whole safety
# instructions together, which pushes some chunks past 800 tokens.
