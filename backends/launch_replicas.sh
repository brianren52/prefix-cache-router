#!/usr/bin/env bash
# Start, stop, or check several llama-server replicas on consecutive ports.
#
# Usage:
#   backends/launch_replicas.sh start [N]   # start N replicas (default 3) on ports 8081, 8082, ...
#   backends/launch_replicas.sh status      # health of each running replica
#   backends/launch_replicas.sh stop        # stop all replicas started by this script
#
# Settings (override with environment variables):
#   MODEL      path to the GGUF model     (default models/qwen2.5-0.5b-instruct-q4_k_m.gguf)
#   BASE_PORT  first port                 (default 8081)
#   CTX        context size per replica   (default 4096; split evenly across slots)
#   SLOTS      parallel slots per replica (default 1)
#   THREADS    CPU threads per replica    (default: llama-server's own default)
#   EXTRA_ARGS any other llama-server flags, passed through as-is (default: none)
#
# Examples:
#   SLOTS=2 CTX=8192 backends/launch_replicas.sh start 4
#   THREADS=2 EXTRA_ARGS="-ngl 0" backends/launch_replicas.sh start 4   # CPU-only, 2 threads each

set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=${MODEL:-models/qwen2.5-0.5b-instruct-q4_k_m.gguf}
BASE_PORT=${BASE_PORT:-8081}
CTX=${CTX:-4096}
SLOTS=${SLOTS:-1}
THREADS=${THREADS:-}
EXTRA_ARGS=${EXTRA_ARGS:-}
LOG_DIR=logs/replicas
PID_FILE=$LOG_DIR/pids

start() {
  local n=${1:-3}
  if [[ -s $PID_FILE ]]; then
    echo "Replicas already running (see $PID_FILE). Run '$0 stop' first." >&2
    exit 1
  fi
  if [[ ! -f $MODEL ]]; then
    echo "Model not found: $MODEL" >&2
    exit 1
  fi
  mkdir -p "$LOG_DIR"

  echo "Starting $n replicas: ctx=$CTX slots=$SLOTS (=$((CTX / SLOTS)) tokens per slot)" \
    "threads=${THREADS:-default} extra=[${EXTRA_ARGS}]"
  for ((i = 0; i < n; i++)); do
    local port=$((BASE_PORT + i))
    local args=(-m "$MODEL" --host 127.0.0.1 --port "$port" -c "$CTX" -np "$SLOTS")
    [[ -n $THREADS ]] && args+=(-t "$THREADS")
    # Unquoted on purpose: split "-ngl 0 --foo bar" into separate flags.
    # shellcheck disable=SC2206
    [[ -n $EXTRA_ARGS ]] && args+=($EXTRA_ARGS)
    nohup llama-server "${args[@]}" >"$LOG_DIR/replica-$port.log" 2>&1 &
    echo "$! $port" >>"$PID_FILE"
    echo "  replica $i: port $port, pid $!, log $LOG_DIR/replica-$port.log"
  done

  echo "Waiting for replicas to load the model..."
  while read -r pid port; do
    for ((t = 0; t < 60; t++)); do
      if curl -sf "http://127.0.0.1:$port/health" >/dev/null; then
        echo "  port $port ready"
        continue 2
      fi
      if ! kill -0 "$pid" 2>/dev/null; then
        echo "  port $port: process exited. Check $LOG_DIR/replica-$port.log" >&2
        continue 2
      fi
      sleep 1
    done
    echo "  port $port: not ready after 60s. Check $LOG_DIR/replica-$port.log" >&2
  done <"$PID_FILE"
}

stop() {
  if [[ ! -s $PID_FILE ]]; then
    echo "No replicas recorded in $PID_FILE."
    return
  fi
  while read -r pid port; do
    if kill "$pid" 2>/dev/null; then
      echo "Stopped replica on port $port (pid $pid)"
    else
      echo "Replica on port $port (pid $pid) was not running"
    fi
  done <"$PID_FILE"
  rm -f "$PID_FILE"
}

status() {
  if [[ ! -s $PID_FILE ]]; then
    echo "No replicas recorded in $PID_FILE."
    return
  fi
  while read -r pid port; do
    if curl -sf "http://127.0.0.1:$port/health" >/dev/null; then
      echo "port $port (pid $pid): healthy"
    else
      echo "port $port (pid $pid): NOT responding"
    fi
  done <"$PID_FILE"
}

case ${1:-} in
  start) start "${2:-3}" ;;
  stop) stop ;;
  status) status ;;
  *)
    echo "Usage: $0 {start [N]|stop|status}" >&2
    exit 1
    ;;
esac
