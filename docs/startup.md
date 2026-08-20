# Startup

## Safety

Use dedicated ports and a dedicated temporary directory/venv. Do not restart,
kill, reconfigure, or bind over the production gateway on port 8007. Keep
`CUDA_VISIBLE_DEVICES` explicit for each model process.

## Preconditions

1. Generate the canonical 546-tool taxonomy/schema files as described in the
   README and verify `data/DATA_INTEGRITY.json`.
2. Copy `.env.example` to `.env`; use only local paths and service URLs.
3. Set `SOULX_SOURCE_DIR` to the Apache-2.0 upstream checkout at commit
   `a0b9063843df69619b087b95b74597b2176910b8`, `SOULX_MODEL_DIR` to the
   external `Soul-AILab/SoulX-Duplug-0.6B` snapshot, and `SOULX_URL` to the
   dedicated `/turn` endpoint (default port 18850). Missing assets are
   blockers, not mock-success fallbacks. Prompt
   classification and response generation share the Qwen3-Omni engine.
4. Keep `INTENT_CLASSIFIER=fast_prompt`, `OMNI_INTENT_HEAD_ENABLED=0`, and
   `TOOL_EXECUTOR_MODE=demo` for the safe default demo.

## Processes

For isolated environments, start each component separately:

```bash
set -a; source .env; set +a
cd "${SOULX_SOURCE_DIR}" && "${SOULX_PYTHON}" -m uvicorn server:app \
  --host 127.0.0.1 --port 18850 --workers 1
nonrag-chattts
nonrag-qwen-engine
nonrag-realtime
python -m http.server "${WEB_PORT:-8080}" --directory web
```

Use `bash scripts/democtl.sh preflight`, then `start|status|stop`. It records
one PID file per process, verifies command ownership before `kill -TERM`, and
never uses `pkill` or broad process matching. `start_demo.sh` delegates to it.

Open `http://127.0.0.1:8080`. Expected events are SoulX partial/final, one
structured classification plan, parallel batches, Agenda states, per-task
tool receipts, LLM deltas, TTS audio deltas, and EOS-relative latency
milestones.

When `TOOL_EXECUTOR_MODE=demo`, low-confidence calls pause and emit
`agenda.confirmation_required`. The browser exposes the classification path,
selected schema/arguments, and risk. Approval reaches only the process-local
CarSim executor; rejection emits a cancelled receipt. Real executor mode keeps
its normal clarification/refusal behavior and does not consume UI approval.

## H20 validation

Copy the repository into a new temporary directory and use an existing
compatible venv. Check all selected ports before starting. Do not use
`pkill -f`; if a dedicated test process must be stopped, identify and stop its
exact PID. Use dedicated 8860/8861/8852/8853 ports (or other free ports);
never bind, stop, or reconfigure 8007. Syntax/unit tests do not require any
production service.
