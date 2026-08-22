#!/usr/bin/env bash
# Rebuilds models/Qwen3.5-0.8B-Q4_K_M-embd-q4K.gguf from the distributed model.
#
# What this produces: the same model with exactly one tensor changed --
# token_embd.weight lowered from Q6_K to Q4_K. That tensor is 198.9 MiB of the
# 497 MiB of weights (40%), because the vocabulary is 248,320 tokens and the
# embedding is tied (there is no separate output.weight). Lowering it removes
# 62.5 MiB, which is what the 2 GB Raspberry Pi 4 target needs; it does not
# speed up prompt processing, only generation (measured below).
#
# Why every other tensor is pinned: the distributed file is an Unsloth dynamic
# quantization, not a stock Q4_K_M. Qwen3.5-0.8B is a hybrid model -- 18 of its
# 24 blocks use an SSM path -- and Unsloth deliberately protects it:
# ssm_alpha/ssm_beta at Q8_0, ssm_out and attn_qkv at Q5_K. Running
# llama-quantize with a bare Q4_K_M preset silently overrides 75 tensors and
# demotes all of that, for 0.7 MiB of savings.
#
# Measured on the manual text (llama-perplexity, 19,250 tokens, 37 chunks):
#
#   distributed model                          PPL 4.2919      507.8 MiB
#   preset only, token_embd untouched          PPL 4.3661 (+1.73%)  504.8 MiB
#   preset + token_embd q4_K                   PPL 4.4116 (+2.79%)  442.3 MiB
#   pinned + token_embd q4_K   (this script)   PPL 4.3330 (+0.96%)  445.3 MiB
#
# The collateral damage from the preset (+0.074) is 1.8x the change actually
# wanted (+0.041). Note every difference here is smaller than the single-run
# uncertainty (+/-0.116) on a corpus this size, so the golden set is the
# deciding evidence, not these numbers: see data/sweep-embd-q4K.json.
#
# Speed (llama-bench, 4 threads, x86):
#   pp1024  159.63 -> 157.69 t/s   unchanged; logits are computed for one token
#   tg128    36.83 ->  40.92 t/s   +11.1%, tracking the 12.3% size reduction
#
# Requires a llama.cpp build with llama-quantize. LLAMA_CPP_BIN can point at
# one; it defaults to the tree next to this project.

set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="${LLAMA_CPP_BIN:-$BASE_DIR/../rag/llama.cpp/build/bin}"
QUANTIZE="$BIN_DIR/llama-quantize"

SRC="$BASE_DIR/models/Qwen3.5-0.8B-Q4_K_M.gguf"
DST="$BASE_DIR/models/Qwen3.5-0.8B-Q4_K_M-embd-q4K.gguf"
TYPES="$BASE_DIR/data/qwen35-tensor-types.txt"

if [ ! -x "$QUANTIZE" ]; then
  echo "llama-quantize not found at $QUANTIZE" >&2
  echo "set LLAMA_CPP_BIN to a llama.cpp build directory" >&2
  exit 1
fi

export LD_LIBRARY_PATH="$BIN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# --dry-run first: it prints one "->" line per tensor whose type changes, and
# that count must be exactly 1. Anything else means the pin list no longer
# matches the source file -- regenerate it before trusting the output.
CHANGED="$("$QUANTIZE" --dry-run --allow-requantize \
  --tensor-type-file "$TYPES" --token-embedding-type q4_K \
  "$SRC" Q4_K_M 2>&1 | grep -cE "size =.*MiB ->.*MiB" || true)"

if [ "$CHANGED" != "1" ]; then
  echo "expected exactly 1 tensor to change type, got $CHANGED" >&2
  echo "regenerate $TYPES from $SRC before quantizing" >&2
  exit 1
fi

exec "$QUANTIZE" --allow-requantize \
  --tensor-type-file "$TYPES" \
  --token-embedding-type q4_K \
  "$SRC" "$DST" Q4_K_M 4
