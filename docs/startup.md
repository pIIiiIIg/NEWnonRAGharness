# Startup

## Safety

Use dedicated ports and a dedicated temporary directory/venv. Do not restart,
kill, reconfigure, or bind over the production gateway on port 8007. Keep
`CUDA_VISIBLE_DEVICES` explicit for each model process.

## Preconditions

1. Generate the canonical 546-tool taxonomy/schema files as described in the
   README and verify `data/DATA_INTEGRITY.json`.
2. Copy `.env.example` to `.env`; use only local paths and service URLs.
3. Start or identify dedicated SoulX, planner Qwen, Qwen3-Omni stream, TTS,
   and tool-executor services. The tool executor must return:
   `{"success": true|false, "payload": ..., "error": ...}`.

## Processes

For isolated environments, start each component separately:

```bash
set -a; source .env; set +a
nonrag-chattts
nonrag-qwen-engine
nonrag-realtime
python -m http.server "${WEB_PORT:-8080}" --directory web
```

Or use `bash scripts/start_demo.sh`. Its trap only terminates child processes
created by that script.

Open `http://127.0.0.1:8080`. Expected events are SoulX partial/final, one
structured classification plan, parallel batches, Agenda states, per-task
tool receipts, LLM deltas, TTS audio deltas, and EOS-relative latency
milestones.

## H20 validation

Copy the repository into a new temporary directory and use an existing
compatible venv. Check all selected ports before starting. Do not use
`pkill -f`; if a dedicated test process must be stopped, identify and stop its
exact PID. Use dedicated 8860/8861/8852/8853 ports (or other free ports);
never bind, stop, or reconfigure 8007. Syntax/unit tests do not require any
production service.
