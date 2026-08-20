#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
bash "${ROOT}/scripts/democtl.sh" start
echo "Demo UI: http://127.0.0.1:${WEB_PORT:-8080}"
echo "Realtime WS: ws://127.0.0.1:${REALTIME_PORT:-8860}"
