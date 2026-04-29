#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_DIR="$ROOT_DIR/runtime"
PID_FILE="$RUNTIME_DIR/server.pid"
LOG_FILE="$RUNTIME_DIR/uvicorn.log"
VENV_PY="$ROOT_DIR/.venv/bin/python"

mkdir -p "$RUNTIME_DIR"

get_host_port() {
  cd "$ROOT_DIR"
  "$VENV_PY" - <<'PY'
from cctv_cv.config import Settings
s = Settings.from_env()
print(s.host)
print(s.port)
PY
}

read_host_port() {
  mapfile -t host_port < <(get_host_port)
  HOST="${host_port[0]}"
  PORT="${host_port[1]}"
}

find_matching_pids() {
  pgrep -f "uvicorn cctv_cv.main:app" || true
}

is_running() {
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid="$(cat "$PID_FILE")"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  fi
  local pids
  pids="$(find_matching_pids)"
  if [[ -n "$pids" ]]; then
    echo "$pids" | head -n 1 >"$PID_FILE"
    return 0
  fi
  return 1
}

cmd_start() {
  if is_running; then
    echo "server already running: pid=$(cat "$PID_FILE")"
    exit 0
  fi
  read_host_port
  cd "$ROOT_DIR"
  nohup env PYTHONUNBUFFERED=0 \
    "$VENV_PY" -m uvicorn cctv_cv.main:app --host "$HOST" --port "$PORT" --no-access-log \
    >>"$LOG_FILE" 2>&1 &
  echo $! >"$PID_FILE"
  sleep 1
  if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "server failed to start; inspect $LOG_FILE" >&2
    exit 1
  fi
  echo "started pid=$(cat "$PID_FILE") host=$HOST port=$PORT log=$LOG_FILE"
}

cmd_stop() {
  if ! is_running; then
    rm -f "$PID_FILE"
    echo "server not running"
    exit 0
  fi
  local pid pids
  pids="$(find_matching_pids)"
  if [[ -z "$pids" && -f "$PID_FILE" ]]; then
    pids="$(cat "$PID_FILE")"
  fi
  for pid in $pids; do
    kill "$pid" 2>/dev/null || true
  done
  for _ in $(seq 1 30); do
    local still_running
    still_running=""
    for pid in $pids; do
      if kill -0 "$pid" 2>/dev/null; then
        still_running=1
      fi
    done
    if [[ -z "$still_running" ]]; then
      rm -f "$PID_FILE"
      echo "stopped pids: $pids"
      exit 0
    fi
    sleep 0.2
  done
  for pid in $pids; do
    kill -9 "$pid" 2>/dev/null || true
  done
  rm -f "$PID_FILE"
  echo "force-stopped pids: $pids"
}

cmd_status() {
  if is_running; then
    read_host_port
    local pids
    pids="$(find_matching_pids)"
    if [[ -n "$pids" ]]; then
      echo "$pids" | head -n 1 >"$PID_FILE"
    fi
    echo "running pid=$(cat "$PID_FILE") host=$HOST port=$PORT log=$LOG_FILE"
  else
    echo "stopped"
  fi
}

cmd_restart() {
  cmd_stop
  cmd_start
}

cmd_tail() {
  touch "$LOG_FILE"
  tail -n 80 "$LOG_FILE"
}

usage() {
  cat <<'EOF'
Usage: scripts/server_ctl.sh <start|stop|restart|status|tail>
EOF
}

case "${1:-}" in
  start) cmd_start ;;
  stop) cmd_stop ;;
  restart) cmd_restart ;;
  status) cmd_status ;;
  tail) cmd_tail ;;
  *) usage; exit 1 ;;
esac
