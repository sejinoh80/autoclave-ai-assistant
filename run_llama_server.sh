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
  --host "${LLAMA_HOST:-0.0.0.0}" \
  -t 4 \
  -c "${LLAMA_CTX:-3072}" \
  -np 1 \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  -cram "${LLAMA_CACHE_RAM:-448}" \
  --repeat-penalty 1.1 \
  --repeat-last-n 256 \
  --dry-multiplier 0.8 \
  --dry-allowed-length 2 \
  --reasoning off

# -cram bounds the server-side prompt cache. The default is 8192 MiB, and every
# distinct RAG prompt adds ~77 MB of saved KV state, so on the 2 GB Raspberry
# Pi 4 target the default gets llama-server killed by the OOM killer after
# roughly ten questions. Measured over 24 golden-set queries: 820 MB -> 3498 MB
# with the default, 812 MB -> 915 MB with the cache disabled.
#
# 448 MiB, not 0: the cache is what lets a later question reuse the KV of a
# prompt it shares a prefix with. On the Pi, prompt processing is 79-85% of a
# query (60-92 s of 70-110 s), so those hits are the single largest lever
# available. Measured on the Pi, revisiting three earlier questions:
#
#     A  96.7 s -> 31.0 s   B  109.5 s -> 17.6 s   C  71.8 s -> 10.4 s
#
# All three came back at 100% prompt cache (pp 0.4 s); what remains is purely
# generation. Sizing matters and is easy to get wrong: a cache entry costs one
# slot context, ~83 MB at -c 3072 (~107 MB at 4096), NOT the length of the
# prompt stored in it. At -cram 256 the entries were evicted before they could
# be reused -- the log said "making room for prompt cache entry, removing
# oldest entry" and every revisit missed. 448 MiB holds about five. With three
# resident the Pi measured 919 MB used of 1838 MB, 918 MB still available, no
# eviction and no OOM. Raise it only against that per-entry cost.
#
# Note this is separate from in-slot prefix reuse, which works even at -cram 0:
# consecutive queries already share the 314-token system prompt (measured: 319
# tokens reported cached).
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
# -c 3072, down from 4096. Unused context is nearly free at runtime (the two
# measured 9 MB apart, since KV pages fault in only as used), but it is NOT
# free in the prompt cache: an entry is sized by the slot context, so 4096
# costs ~107 MB per cached prompt against ~83 MB at 3072 -- a fifth fewer
# questions cached for the same -cram.
#
# 3072 still clears the worst case with room to spare: the longest golden-set
# prompt is 2137 tokens at FINAL_TOP_K=4, plus 512 generated, is 2649. That
# leaves 423 tokens of headroom, which is thinner than before. Re-measure the
# longest prompt after any manual revision -- llama-server rejects an
# over-length request outright (HTTP 400), it does not truncate.
#
# --cache-reuse is not set: this model's context does not support KV shifting,
# and llama-server logs "cache_reuse is not supported by this context, it will
# be disabled" whenever it is passed.
