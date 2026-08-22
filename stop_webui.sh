#!/usr/bin/env bash
set -uo pipefail

# Stops the webui started by run_webui.sh: both the `uv run` wrapper and the
# python child it spawns. llama-server / the embedding server are left alone
# (use stop_llama_server.sh for those).
PATTERN="python -m rag\.webui"

# pgrep -f matches any command line containing the pattern, including shells
# that merely mention it, so keep only actual uv/python processes.
webui_pids() {
  local pids="" pid comm
  for pid in $(pgrep -f "$PATTERN" 2>/dev/null); do
    comm="$(ps -p "$pid" -o comm= 2>/dev/null)"
    case "$comm" in
      uv|python|python3|python3.*) pids="${pids:+$pids }$pid" ;;
    esac
  done
  echo "$pids"
}

PIDS="$(webui_pids)"

if [ -z "$PIDS" ]; then
  echo "No running rag.webui process found."
  exit 0
fi

echo "Stopping rag.webui (PID: $PIDS)..."
kill $PIDS

for _ in $(seq 1 10); do
  PIDS="$(webui_pids)"
  if [ -z "$PIDS" ]; then
    echo "rag.webui stopped."
    exit 0
  fi
  sleep 0.5
done

echo "rag.webui did not stop gracefully, force killing (PID: $PIDS)..."
kill -9 $PIDS
echo "rag.webui force killed."
