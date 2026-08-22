#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BIN_DIR="$BASE_DIR/llama.cpp/build/bin"
BINARY="$BIN_DIR/llama-server"
MODEL="$BASE_DIR/models/Qwen3.5-0.8B-Q4_K_M.gguf"

# The binary carries an absolute RUNPATH to the machine it was built on, so point
# the loader at the copies bundled here. LD_LIBRARY_PATH is searched before
# DT_RUNPATH, so these win.
export LD_LIBRARY_PATH="$BIN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

exec "$BINARY" \
  -m "$MODEL" \
  --port 8080 \
  -t 4 \
  -c 4096 \
  -np 1 \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  -cram 0 \
  --repeat-penalty 1.1 \
  --repeat-last-n 256 \
  --dry-multiplier 0.8 \
  --dry-allowed-length 2 \
  --reasoning off

# -cram 0 disables the server-side prompt cache. Its default budget is 8192 MiB,
# and every distinct RAG prompt adds ~77 MB of saved KV state, so on the 2 GB
# Raspberry Pi 4 target the server is killed by the OOM killer after roughly ten
# questions. Measured over 24 golden-set queries: 820 MB -> 3498 MB with the
# default, 812 MB -> 915 MB with -cram 0. Raise it only on a host with RAM to
# spare, and always to a bounded value.
#
# -b / -ub are deliberately left at llama.cpp's defaults (2048 / 512). Setting
# -b 512 -ub 256 saves ~40 MB resident, but a 4-configuration sweep of the
# golden set (rag.sweep) measured answer accuracy at:
#
#                          -ub 512   -ub 256   -ub 128     mean
#     distributed model       98.6%     93.2%     93.2%    95.0%
#     embd-q4K candidate      91.9%     97.3%     98.6%    95.9%
#
# The ranking inverts between two models that average the same, so no -ub value
# is "better" -- the spread is measurement noise an A/B has to average over,
# not a property to tune. -b is inert: -b 2048 and -b 1024 at the same -ub gave
# byte-identical answers on all 74 items. Across different -ub values only
# 23-24 of 74 answers match textually, so this is not a marginal perturbation.
#
# 40 MB is not worth an unvalidated numerical path: the Pi budget fits without
# it (~1193 MB non-reclaimable of 1838 MB), and the default is what upstream
# tests. Pick the default because there is no evidence for anything else --
# not because 512 measured best on one model.
# Run `uv run python -m rag.sweep` before changing either flag.
#
# -c 4096 is deliberately larger than needed: the longest golden-set prompt is
# 2137 tokens at FINAL_TOP_K=4, and unused context costs almost nothing because
# KV pages are only faulted in as they are used (4096 vs 3072 measured 9 MB
# apart). The headroom absorbs a manual revision without a silent truncation.
#
# --cache-reuse is not set: this model's context does not support KV shifting,
# and llama-server logs "cache_reuse is not supported by this context, it will
# be disabled" whenever it is passed.
