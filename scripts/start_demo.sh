#!/usr/bin/env bash
# Start the STCP-DSS demo: FastAPI backend (8000) + Next.js dashboard (3000).
# Usage: scripts/start_demo.sh [--rebuild]      Ctrl+C stops both. Logs go to logs/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
API_PORT="${API_PORT:-8000}"
WEB_PORT="${WEB_PORT:-3000}"
REBUILD=0
[[ "${1:-}" == "--rebuild" ]] && REBUILD=1
mkdir -p "$ROOT/logs"

fail() { echo "ERROR: $*" >&2; exit 1; }
info() { echo "==> $*"; }

if [[ -x "$ROOT/.venv/Scripts/python.exe" ]]; then PY="$ROOT/.venv/Scripts/python.exe"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then PY="$ROOT/.venv/bin/python"
else fail "Python venv not found in .venv (see README 'Setup')."; fi
command -v node >/dev/null || fail "Node.js is not on PATH."
command -v curl >/dev/null || fail "curl is required."
[[ -f "$ROOT/reports/models/demo/test_day.csv" ]] \
  || fail "Demo artifacts missing. Run: python backend/scripts/train_all.py"
[[ -f "$ROOT/models/forecast_15min.joblib" ]] \
  || echo "WARNING: models/*.joblib missing; dashboard still works from precomputed outputs." >&2

port_busy() { curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$1/" && return 0 || return 1; }
port_busy "$API_PORT" && fail "Port $API_PORT is already in use."
port_busy "$WEB_PORT" && fail "Port $WEB_PORT is already in use."

wait_http() {  # url seconds
  local i
  for ((i = 0; i < $2 * 2; i++)); do
    [[ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "$1")" == "200" ]] && return 0
    sleep 0.5
  done
  return 1
}

export NEXT_PUBLIC_API_URL="http://localhost:$API_PORT" NEXT_TELEMETRY_DISABLED=1
cd "$ROOT/frontend"
[[ -d node_modules ]] || { info "Installing frontend dependencies (npm ci)"; npm ci; }
if [[ $REBUILD == 1 || ! -f .next/BUILD_ID ]]; then
  info "Building dashboard (NEXT_PUBLIC_API_URL=$NEXT_PUBLIC_API_URL)"
  npm run build
fi

API_PID=""; WEB_PID=""; CLEANED=0
cleanup() {
  [[ $CLEANED == 1 ]] && return
  CLEANED=1
  info "Stopping servers"
  [[ -n "$WEB_PID" ]] && kill "$WEB_PID" 2>/dev/null || true
  [[ -n "$API_PID" ]] && kill "$API_PID" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

info "Starting API on http://127.0.0.1:$API_PORT"
cd "$ROOT"
"$PY" backend/scripts/serve.py --port "$API_PORT" >"$ROOT/logs/api.log" 2>&1 &
API_PID=$!
wait_http "http://127.0.0.1:$API_PORT/health" 60 || fail "API did not start. See logs/api.log"

info "Starting dashboard on http://localhost:$WEB_PORT"
cd "$ROOT/frontend"
node node_modules/next/dist/bin/next start -p "$WEB_PORT" >"$ROOT/logs/web.log" 2>&1 &
WEB_PID=$!
wait_http "http://localhost:$WEB_PORT/" 60 || fail "Dashboard did not start. See logs/web.log"

echo
echo "STCP-DSS demo is running"
echo "  Dashboard: http://localhost:$WEB_PORT"
echo "  API docs:  http://127.0.0.1:$API_PORT/docs"
echo "Press Ctrl+C to stop both servers."
wait
