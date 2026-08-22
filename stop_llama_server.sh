#!/usr/bin/env bash
set -uo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BINARY="$BASE_DIR/llama.cpp/build/bin/llama-server"

PIDS="$(pgrep -f "$BINARY" || true)"

if [ -z "$PIDS" ]; then
  echo "No running llama-server process found."
  exit 0
fi

echo "Stopping llama-server (PID: $PIDS)..."
kill $PIDS

for _ in $(seq 1 10); do
  PIDS="$(pgrep -f "$BINARY" || true)"
  if [ -z "$PIDS" ]; then
    echo "llama-server stopped."
    exit 0
  fi
  sleep 0.5
done

echo "llama-server did not stop gracefully, force killing (PID: $PIDS)..."
kill -9 $PIDS
echo "llama-server force killed."
