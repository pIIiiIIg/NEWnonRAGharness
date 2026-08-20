#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="${DEMO_RUN_DIR:-${ROOT}/.demo-run}"
LOG_DIR="${DEMO_LOG_DIR:-${RUN_DIR}/logs}"
PYTHON="${PYTHON:-python}"
SOULX_PYTHON="${SOULX_PYTHON:-${PYTHON}}"
QWEN_PYTHON="${QWEN_PYTHON:-${PYTHON}}"
TTS_PYTHON="${TTS_PYTHON:-${PYTHON}}"
APP_PYTHON="${APP_PYTHON:-${PYTHON}}"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
SOULX_SOURCE_DIR="${SOULX_SOURCE_DIR:-}"
SOULX_MODEL_DIR="${SOULX_MODEL_DIR:-}"
mkdir -p "${RUN_DIR}" "${LOG_DIR}"

service_pid() {
  local name="$1"
  local file="${RUN_DIR}/${name}.pid"
  [[ -f "${file}" ]] && tr -d '[:space:]' <"${file}"
}

is_live() {
  local pid="$1"
  [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null
}

start_one() {
  local name="$1"; shift
  local pid
  pid="$(service_pid "${name}" || true)"
  if is_live "${pid}"; then
    echo "${name}: already running pid=${pid}"
    return
  fi
  nohup "$@" >"${LOG_DIR}/${name}.log" 2>&1 &
  pid=$!
  echo "${pid}" >"${RUN_DIR}/${name}.pid"
  sleep 1
  if ! is_live "${pid}"; then
    echo "${name}: failed; inspect ${LOG_DIR}/${name}.log" >&2
    return 1
  fi
  echo "${name}: started pid=${pid}"
}

stop_one() {
  local name="$1"
  local file="${RUN_DIR}/${name}.pid"
  local pid
  pid="$(service_pid "${name}" || true)"
  if ! is_live "${pid}"; then
    rm -f "${file}"
    echo "${name}: not running"
    return
  fi
  local command
  command="$(tr '\0' ' ' <"/proc/${pid}/cmdline" 2>/dev/null || true)"
  if [[ "${command}" != *"${ROOT}"* && "${command}" != *"nonrag_streaming"* && "${command}" != *"server.app"* ]]; then
    echo "${name}: refusing pid=${pid}; command does not match demo: ${command}" >&2
    return 1
  fi
  kill -TERM "${pid}"
  for _ in {1..20}; do
    is_live "${pid}" || break
    sleep 0.25
  done
  if is_live "${pid}"; then
    echo "${name}: pid=${pid} did not stop" >&2
    return 1
  fi
  rm -f "${file}"
  echo "${name}: stopped pid=${pid}"
}

preflight() {
  local soulx_commit
  soulx_commit="$(git -C "${SOULX_SOURCE_DIR}" rev-parse HEAD 2>/dev/null || true)"
  if [[ "${soulx_commit}" != "a0b9063843df69619b087b95b74597b2176910b8" ]]; then
    echo "SOULX_SOURCE_DIR must be pinned at a0b9063843df69619b087b95b74597b2176910b8" >&2
    return 1
  fi
  "${APP_PYTHON}" - <<'PY'
import importlib.util
import os
import socket
from pathlib import Path
from urllib.parse import urlparse

required = ("websockets", "httpx")
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit("missing Python modules: " + ", ".join(missing))
model = os.environ.get("OMNI_MODEL_PATH", "").strip()
if not model or not Path(model).is_dir():
    raise SystemExit("OMNI_MODEL_PATH must be an existing local directory")
chattts = os.environ.get("CHATTTS_PATH", "").strip()
if not chattts or not Path(chattts).is_dir():
    raise SystemExit("CHATTTS_PATH must be an existing local offline model directory")
soulx_source = Path(os.environ.get("SOULX_SOURCE_DIR", "")).expanduser()
soulx_model = Path(os.environ.get("SOULX_MODEL_DIR", "")).expanduser()
if not (soulx_source / "server.py").is_file() or not (soulx_source / "LICENSE").is_file():
    raise SystemExit("SOULX_SOURCE_DIR must be the pinned SoulX-Duplug checkout")
if not soulx_model.is_dir():
    raise SystemExit("SOULX_MODEL_DIR must be the local SoulX-Duplug-0.6B artifact")
required_soulx = (
    "glm-4-voice-tokenizer",
    "Qwen3-0.6B-expand_vocab_v2",
    "SoulX-Duplug/SoulX-Duplug-0.6B-Bilingual.pth",
)
missing_soulx = [item for item in required_soulx if not (soulx_model / item).exists()]
if missing_soulx:
    raise SystemExit("SOULX_MODEL_DIR is incomplete: " + ", ".join(missing_soulx))
for name, default in (
    ("SOULX_URL", "ws://127.0.0.1:18850/turn"),
    ("TTS_STREAM_URL", "http://127.0.0.1:8852/tts_stream"),
    ("QWEN_ENGINE_URL", "ws://127.0.0.1:8853"),
):
    parsed = urlparse(os.environ.get(name, default))
    print(f"{name}={parsed.geturl()}")
    if name == "SOULX_URL":
        if parsed.path != "/turn":
            raise SystemExit("SOULX_URL must use the upstream /turn WebSocket path")
        with socket.socket() as probe:
            probe.settimeout(1)
            state = "listening" if probe.connect_ex(
                (parsed.hostname or "127.0.0.1", parsed.port or 80)
            ) == 0 else "free"
            print(f"SOULX_PORT={state}")
with socket.socket() as sock:
    print("port8007=" + ("in-use (untouched)" if sock.connect_ex(("127.0.0.1", 8007)) == 0 else "free"))
print("executor=" + os.environ.get("TOOL_EXECUTOR_MODE", "demo"))
print("intent_classifier=" + os.environ.get("INTENT_CLASSIFIER", "fast_prompt"))
print("intent_head=" + os.environ.get("OMNI_INTENT_HEAD_ENABLED", "0"))
PY
  "${QWEN_PYTHON}" -c 'import torch, transformers'
  "${TTS_PYTHON}" -c 'import ChatTTS, numpy'
  "${SOULX_PYTHON}" -c 'import fastapi, modelscope, peft, pytorch_lightning, torch, transformers'
}

status() {
  for name in soulx qwen tts realtime web; do
    local pid
    pid="$(service_pid "${name}" || true)"
    echo "${name}: $([[ -n "${pid}" ]] && echo "pid=${pid}" || echo "no pidfile") $(
      is_live "${pid}" && echo live || echo stopped
    )"
  done
  "${APP_PYTHON}" - <<'PY'
import os
import socket
from urllib.parse import urlparse

url = urlparse(os.environ.get("SOULX_URL", "ws://127.0.0.1:18850/turn"))
with socket.socket() as probe:
    probe.settimeout(1)
    healthy = probe.connect_ex((url.hostname or "127.0.0.1", url.port or 18850)) == 0
print("soulx.health=" + ("listening" if healthy else "unavailable"))
PY
}

case "${1:-}" in
  preflight)
    preflight
    ;;
  start)
    preflight
    export INTENT_CLASSIFIER="${INTENT_CLASSIFIER:-fast_prompt}"
    export OMNI_INTENT_HEAD_ENABLED="${OMNI_INTENT_HEAD_ENABLED:-0}"
    export OMNI_INTENT_HEAD_REQUIRED="${OMNI_INTENT_HEAD_REQUIRED:-0}"
    export TOOL_EXECUTOR_MODE="${TOOL_EXECUTOR_MODE:-demo}"
    export QWEN_ENGINE_PORT="${QWEN_ENGINE_PORT:-8853}"
    export TTS_PORT="${TTS_PORT:-8852}"
    export REALTIME_PORT="${REALTIME_PORT:-8860}"
    export SOULX_URL="${SOULX_URL:-ws://127.0.0.1:18850/turn}"
    soulx_port="$("${APP_PYTHON}" -c 'import os; from urllib.parse import urlparse; print(urlparse(os.environ["SOULX_URL"]).port)')"
    if [[ ! -e "${SOULX_SOURCE_DIR}/pretrained_models" ]]; then
      ln -s "${SOULX_MODEL_DIR}" "${SOULX_SOURCE_DIR}/pretrained_models"
    fi
    start_one soulx bash -lc "cd \"${SOULX_SOURCE_DIR}\" && exec \"${SOULX_PYTHON}\" -m uvicorn server:app --host 127.0.0.1 --port \"${soulx_port}\" --workers 1"
    start_one qwen "${QWEN_PYTHON}" -m nonrag_streaming.qwen_engine
    start_one tts "${TTS_PYTHON}" -m nonrag_streaming.tts_service
    start_one realtime "${APP_PYTHON}" -m server.app
    start_one web "${APP_PYTHON}" -m http.server "${WEB_PORT:-8080}" --directory "${ROOT}/web"
    status
    ;;
  stop)
    stop_one web
    stop_one realtime
    stop_one tts
    stop_one qwen
    stop_one soulx
    ;;
  status)
    status
    ;;
  *)
    echo "usage: $0 {preflight|start|status|stop}" >&2
    exit 2
    ;;
esac
