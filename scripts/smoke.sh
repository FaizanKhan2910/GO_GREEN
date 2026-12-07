#!/usr/bin/env bash
set -euo pipefail
if command -v lsof >/dev/null 2>&1 && lsof -nP -iTCP:8000 -sTCP:LISTEN >/dev/null 2>&1; then
  echo 'Smoke test cannot start: port 8000 is already in use' >&2
  exit 1
fi
./.venv/bin/python scripts/make_fixtures.py
API_KEYS=smoke-key PUBLIC_BASE_URL=http://127.0.0.1:8000 \
  ./.venv/bin/python -m uvicorn prisehat_green.api.main:app --host 127.0.0.1 --port 8000 >/tmp/prisehat-smoke.log 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
ready=false
for _ in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    ready=true
    break
  fi
  sleep 1
done
if [[ "$ready" != true ]]; then
  cat /tmp/prisehat-smoke.log >&2
  exit 1
fi
json=$(curl -fsS -H 'X-API-Key: smoke-key' -F 'sensor_type=rgb' -F 'image=@tests/fixtures/green.png' http://127.0.0.1:8000/api/v1/analyses)
analysis_id=$(./.venv/bin/python -c 'import json,sys; print(json.loads(sys.argv[1])["analysis_id"])' "$json")
curl -fsS -H 'X-API-Key: smoke-key' http://127.0.0.1:8000/api/v1/analyses/$analysis_id/report.pdf -o /tmp/prisehat-smoke-report.pdf
./.venv/bin/python -c 'import os,sys; data=open("/tmp/prisehat-smoke-report.pdf","rb").read(); assert data.startswith(b"%PDF-"); assert len(data)<3_000_000'
