#!/usr/bin/env bash
set -euo pipefail
if command -v lsof >/dev/null 2>&1 && lsof -nP -iTCP:8000 -sTCP:LISTEN >/dev/null 2>&1; then
  echo 'Demo cannot start: port 8000 is already in use' >&2
  exit 1
fi
.venv/bin/python scripts/make_fixtures.py
export API_KEYS=${API_KEYS:-change-me}
export PUBLIC_BASE_URL=${PUBLIC_BASE_URL:-http://127.0.0.1:8000}
.venv/bin/python -m uvicorn prisehat_green.api.main:app --host 127.0.0.1 --port 8000 > /tmp/prisehat-green.log 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
ready=false
for i in {1..30}; do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    ready=true
    break
  fi
  sleep 1
done
if [[ "$ready" != true ]]; then
  cat /tmp/prisehat-green.log >&2
  exit 1
fi
response=$(curl -fsS -H 'X-API-Key: change-me' -F 'sensor_type=rgb' -F 'external_ref=FM-DEMO' -F 'image=@tests/fixtures/green.png' http://127.0.0.1:8000/api/v1/analyses)
printf '%s\n' "$response"
analysis_id=$(.venv/bin/python -c 'import json,sys; print(json.load(sys.stdin)["analysis_id"])' <<< "$response")
curl -fsS -H 'X-API-Key: change-me' -o /tmp/prisehat-report.pdf "http://127.0.0.1:8000/api/v1/analyses/$analysis_id/report.pdf"
file /tmp/prisehat-report.pdf
