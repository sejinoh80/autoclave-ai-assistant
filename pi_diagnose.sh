#!/usr/bin/env bash
# What the Raspberry Pi can actually tell you about a 96-second answer.
#
# Prefill and decode are limited by different things, and on this board most of
# the plausible fixes are decided by facts the board already knows and nobody
# reads. This collects them. It changes nothing and starts nothing; run it on
# the Pi, with the two llama-servers up if you want their side too.
#
#     ./pi_diagnose.sh
#     ./pi_diagnose.sh --bench     # also run llama-bench (several minutes)
#
# The three questions it answers, in order of how much they move the number:
#
#   1. Is the CPU running at its rated clock? A bare Pi 4 under a 96 s all-core
#      NEON load reaches its 80°C limit and drops 1.5 GHz -> 1.0 GHz, and an
#      under-volted supply throttles it further. Both phases scale with clock,
#      so a throttled board is a third slower for a reason no code can fix.
#   2. Does the CPU have the int8 dot product instruction? Every ARM matmul
#      kernel in llama.cpp's repack path requires `asimddp` (dotprod) or
#      `i8mm`. Cortex-A72 -- the Pi 4 -- has neither, so it falls back to
#      emulating each dot product with vmull/vpaddl/vadd, and no quantization
#      type or server flag reaches those kernels. Cortex-A76 (Pi 5) has
#      `asimddp`. This one line is the difference between the two boards.
#   3. Is it a 64-bit userspace? A 32-bit Raspberry Pi OS gets none of the
#      aarch64 NEON paths, on a CPU that is 64-bit capable.
#
# What it deliberately does not measure: per-query prefill and decode. The
# webui already reports those under every answer, split into prompt tokens,
# cached tokens and each phase's tok/s, straight from llama-server's own
# timings. Re-measuring them here would produce a second number to reconcile.

set -uo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="$BASE_DIR/llama.cpp/build/bin"
LLM_URL="${RAG_LLM_SERVER_URL:-http://127.0.0.1:8080/v1}"
EMBED_URL="${RAG_EMBED_SERVER_URL:-http://127.0.0.1:8081/v1}"

RUN_BENCH=0
[ "${1:-}" = "--bench" ] && RUN_BENCH=1

section() { printf '\n== %s ==\n' "$1"; }
have() { command -v "$1" >/dev/null 2>&1; }

section "board"
if [ -r /proc/device-tree/model ]; then
  printf 'model            %s\n' "$(tr -d '\0' < /proc/device-tree/model)"
fi
printf 'kernel arch      %s\n' "$(uname -m)"
# The kernel can be aarch64 while userspace is armhf, which is the case that
# actually costs performance -- llama-server is the userspace half.
if have file && [ -x "$BIN_DIR/llama-server" ]; then
  printf 'llama-server     %s\n' "$(file -b "$BIN_DIR/llama-server" | cut -d, -f1-2)"
fi
# Everything below this point reads ARM-specific facts, so say plainly when
# this is not the target board rather than reporting a Pi 4 verdict about an
# x86 workstation.
ARCH="$(uname -m)"
case "$ARCH" in
  aarch64) IS_ARM=1 ;;
  armv7l|armv6l|armhf)
    IS_ARM=1
    printf 'ACTION           32-bit userspace on a 64-bit-capable CPU: reinstall a\n'
    printf '                 64-bit OS and rebuild llama.cpp. None of the aarch64\n'
    printf '                 NEON kernels are reachable from armhf.\n'
    ;;
  *)
    IS_ARM=0
    printf 'NOTE             %s, not the Raspberry Pi target. The CPU and clock\n' "$ARCH"
    printf '                 sections below only mean something on the device.\n'
    ;;
esac

section "cpu instruction set"
FEATURES="$(grep -m1 -E '^(Features|flags)' /proc/cpuinfo | cut -d: -f2- | xargs || true)"
printf 'features         %s\n' "${FEATURES:-unknown}"
printf 'cores            %s\n' "$(nproc)"
DDP=no; I8MM=no
case " $FEATURES " in *" asimddp "*) DDP=yes ;; esac
case " $FEATURES " in *" i8mm "*) I8MM=yes ;; esac
if [ "$IS_ARM" = 1 ]; then
  printf 'asimddp (dotprod) %s\n' "$DDP"
  printf 'i8mm              %s\n' "$I8MM"
fi
if [ "$IS_ARM" = 1 ] && [ "$DDP" = no ] && [ "$I8MM" = no ]; then
  printf 'NOTE             No int8 dot product in hardware. llama.cpp selects a\n'
  printf '                 repacked matmul kernel only when one of these is\n'
  printf '                 present, so this board runs the emulated path for\n'
  printf '                 every quantization type -- roughly six NEON\n'
  printf '                 instructions where one SDOT would do. Prompt\n'
  printf '                 processing is compute-bound here and no server flag,\n'
  printf '                 quant type or BLAS backend changes that. Only fewer\n'
  printf '                 prompt tokens, a cache hit, or a faster core does.\n'
fi

section "clock and throttling"
if have vcgencmd; then
  T="$(vcgencmd get_throttled 2>/dev/null | cut -d= -f2)"
  printf 'throttled        %s\n' "$T"
  printf 'temp             %s\n' "$(vcgencmd measure_temp 2>/dev/null | cut -d= -f2)"
  ARM_HZ="$(vcgencmd measure_clock arm 2>/dev/null | cut -d= -f2)"
  [ -n "$ARM_HZ" ] && printf 'arm clock        %s MHz\n' "$((ARM_HZ / 1000000))"
  printf 'core volt        %s\n' "$(vcgencmd measure_volts core 2>/dev/null | cut -d= -f2)"
  # Bits 0-3 are live right now, bits 16-19 latch anything seen since boot.
  # The latched bits are the ones that matter: throttling happens deep into a
  # long query, not while an idle board is being polled.
  if [ -n "$T" ] && [ "$T" != "0x0" ]; then
    V=$((T))
    (( V & 0x1 ))     && printf 'ACTIVE           under-voltage now -- the supply cannot hold 5V\n'
    (( V & 0x4 ))     && printf 'ACTIVE           arm frequency capped now\n'
    (( V & 0x8 ))     && printf 'ACTIVE           soft temperature limit reached now\n'
    (( V & 0x10000 )) && printf 'SINCE BOOT       under-voltage occurred -- replace the PSU/cable\n'
    (( V & 0x40000 )) && printf 'SINCE BOOT       arm frequency was capped\n'
    (( V & 0x80000 )) && printf 'SINCE BOOT       temperature limit was reached -- add a heatsink/fan\n'
    printf 'ACTION           A throttled Pi 4 runs 1.0 GHz instead of 1.5 GHz.\n'
    printf '                 Both prefill and decode scale with clock, so this\n'
    printf '                 alone is worth up to a third of the answer time and\n'
    printf '                 costs a heatsink, a fan, or a better supply.\n'
  fi
else
  printf 'vcgencmd         not available (not Raspberry Pi OS?)\n'
fi

GOV_FILE=/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
if [ -r "$GOV_FILE" ]; then
  printf 'governor         %s\n' "$(cat "$GOV_FILE")"
  for f in scaling_cur_freq scaling_min_freq scaling_max_freq; do
    P="/sys/devices/system/cpu/cpu0/cpufreq/$f"
    [ -r "$P" ] && printf '%-16s %s MHz\n' "${f#scaling_}" "$(( $(cat "$P") / 1000 ))"
  done
fi

section "memory"
free -m | sed -n '1,3p'
# Decode reads every weight once per generated token, so it is bound by memory
# bandwidth, not by the CPU. Swapping puts that read on the SD card and the
# answer time stops being measured in seconds.
SWAP_USED="$(free -m | awk '/^Swap:/ {print $3}')"
if [ -n "$SWAP_USED" ] && [ "$SWAP_USED" -gt 0 ] 2>/dev/null; then
  printf 'ACTION           %s MB of swap is in use. On a 2 GB Pi this is the\n' "$SWAP_USED"
  printf '                 usual cause of an answer that took minutes instead of\n'
  printf '                 seconds. Check -cram in run_llama_server.sh.\n'
fi

section "model servers"
for pair in "llm|$LLM_URL" "embed|$EMBED_URL"; do
  name="${pair%%|*}"; url="${pair#*|}"
  base="${url%/v1}"
  props="$(curl -sS --max-time 5 "$base/props" 2>/dev/null)"
  if [ -z "$props" ]; then
    printf '%-6s %-32s unreachable\n' "$name" "$url"
    continue
  fi
  build="$(printf '%s' "$props" | grep -o '"build_info":"[^"]*"' | cut -d'"' -f4)"
  nctx="$(printf '%s' "$props" | grep -o '"n_ctx":[0-9]*' | cut -d: -f2)"
  printf '%-6s %-32s build %s, n_ctx %s\n' "$name" "$url" "${build:-?}" "${nctx:-?}"
done
# /props does not expose -b / -ub, and those are the flags that move golden-set
# accuracy; read the real command line instead, the same way rag.provenance does.
for pid in $(pgrep -f "llama-server" 2>/dev/null); do
  printf 'pid %-8s %s\n' "$pid" "$(tr '\0' ' ' < "/proc/$pid/cmdline")"
  RSS="$(awk '/^VmRSS:/ {print $2}' "/proc/$pid/status" 2>/dev/null)"
  [ -n "$RSS" ] && printf '          rss %s MB\n' "$((RSS / 1024))"
done

if [ "$RUN_BENCH" = 1 ]; then
  section "llama-bench"
  BENCH="$BIN_DIR/llama-bench"
  MODEL="$BASE_DIR/models/Qwen3.5-0.8B-Q4_K_M.gguf"
  if [ ! -x "$BENCH" ]; then
    printf 'llama-bench not built at %s\n' "$BENCH"
  elif [ ! -f "$MODEL" ]; then
    printf 'model not found at %s\n' "$MODEL"
  else
    # pp512 is prompt processing, tg128 is generation -- the two phases the
    # webui reports as 프리필 and 디코드, isolated from retrieval and from the
    # prompt cache. Stop the servers first or they compete for all four cores.
    export LD_LIBRARY_PATH="$BIN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "$BENCH" -m "$MODEL" -t 4 -p 512 -n 128 -r 2
  fi
fi

printf '\n'
