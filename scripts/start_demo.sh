#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

cleanup() {
  jobs -p | xargs -r kill
}
trap cleanup EXIT INT TERM

python -m nonrag_streaming.tts_service &
python -m nonrag_streaming.qwen_engine &
python -m server.app &
python -m http.server "${WEB_PORT:-8080}" --directory "${ROOT}/web" &

echo "Demo UI: http://127.0.0.1:${WEB_PORT:-8080}"
echo "Realtime WS: ws://127.0.0.1:${REALTIME_PORT:-8860}"
wait
