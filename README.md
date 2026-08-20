# NEWnonRAGharness

Non-RAG full-duplex vehicle intent demo. The default server path is:

`Browser mic → SoulX partial/final/endpoint → same Qwen3-Omni fast prompt
classifier → selectable serial/parallel Agenda → hit-only schema + typed safety
validation → safe demo executor → receipt context → same Qwen3-Omni token
stream → independent ChatTTS stream → Browser audio`.

The original Query is sent to planning exactly once. There is no splitter or
per-clause reclassification. The model returns all tasks with
`category/toolset/tool/arguments/depends_on/resources`; independent tasks run
in one parallel batch, while dependencies and shared hardware locks serialize
only the affected tasks. A task failure does not discard successful siblings.

The runtime never invokes BM25, vector search, card retrieval, or top-k tool
selection. Candidate sets are deterministic children of a versioned static
taxonomy.

`NONRAG_AGENDA_STRATEGY=parallel|serial` keeps both execution contracts in one
branch. Parallel performs one whole-query plan and never calls the splitter;
serial splits conservatively and classifies each task-local query in order.
Optional future Head execution uses `NonRAGDecisionFrontier`: complete calibrated
posteriors define a capped static authorization set, then candidate-only
CMTF/router scoring and tool-specific typed parameter compilation run. See
`docs/cmtf-math.md`. The production Head is attached to the active
Qwen3-Omni-30B-A3B Thinker forward; there is no Qwen3-8B production sidecar.
See `docs/omni-shared-intent-head.md`.

## Data integrity

The canonical source is `/home/work/w30083650/car_control_tools.json`: 546
rows in 97 `ToolsetName` categories (96 nonempty runtime toolsets). It contains
545 unique executor names because `wind_proof_mode` occurs in two categories;
the generated taxonomy gives those rows distinct internal IDs while preserving
the same executor name. The original `car_control_dsl.txt` likewise has 546
rows and 100 headings, but only compact argument hints; it is not a canonical
schema source.

Generate release data on a machine that can read the canonical catalog:

```bash
python tools/build_taxonomy.py \
  --source /home/work/w30083650/car_control_tools.json \
  --source-kind canonical --output data
```

Commit only `data/tool_taxonomy.json`, `data/schema_index.json`, and
`data/schemas/*.json`. Do not commit the source catalog, CMTF source rows,
audio, model weights, logs, or credentials. A valid release reports
`canonical_complete=true`, `declared_tool_count=546`, and
`schemas_canonical=true` in both generated indexes.

## Install and verify

```bash
python -m pip install -e ".[dev]"
python -m compileall -q src tests tools eval training
python -m unittest discover -s tests -v
ruff check src tests tools eval training
```

## Running the isolated demo

```bash
cd /tmp/NEWnonRAGharness-demo
export QWEN_PYTHON=/mnt/workspace/w30083650/.venvs/local-voice/bin/python
export APP_PYTHON=/mnt/workspace/w30083650/.venvs/local-voice/bin/python
export TTS_PYTHON=/mnt/workspace/w30083650/.venvs/nonrag-demo-tts/bin/python
export OMNI_MODEL_PATH=/mnt/data/cache/qwen3-omni-30b-a3b-instruct
export SOULX_SOURCE_DIR=/mnt/workspace/w30083650/soulx-demo-20260820/SoulX-Duplug
export SOULX_MODEL_DIR=/mnt/data/models/SoulX-Duplug-0.6B
export SOULX_PYTHON=/mnt/workspace/w30083650/soulx-demo-20260820/venv310/bin/python
export SOULX_URL=ws://127.0.0.1:18850/turn
export CHATTTS_PATH=/path/to/local/ChatTTS
export INTENT_CLASSIFIER=fast_prompt
export OMNI_INTENT_HEAD_ENABLED=0
export TOOL_EXECUTOR_MODE=demo
bash scripts/democtl.sh preflight
bash scripts/democtl.sh start
# Inspect or stop only PIDs owned by this demo:
bash scripts/democtl.sh status
bash scripts/democtl.sh stop
```

`AGENDA_UI_EVENTS=all` emits both `parallel.batch` and complete Agenda state
events. Set it to `batch` or `state` to select one UI strategy. The realtime
websocket remains on 8860 by default and does not touch port 8007.

The Browser strategy selector creates either a serial query-split plan or one
parallel whole-query DAG. Acceptance scenarios:

1. Single intent: “打开空调” — one validated demo receipt.
2. Serial multi-intent: select Serial, “先打开空调，然后把温度调到二十二度”
   — task 2 depends on task 1. In demo executor mode, a low-confidence task
   pauses on `agenda.confirmation_required`; the UI shows path, schema,
   arguments, and risk before confirm/reject. Confirm executes only CarSim;
   rejection produces a cancelled receipt.
3. Parallel multi-intent: select Parallel, “打开空调，同时打开阅读灯”
   — different resources appear in one parallel batch; same-resource tasks
   must appear in separate batches.
4. Conversation: “讲个笑话” — no vehicle executor call.

Missing SoulX or ChatTTS assets are a preflight/runtime blocker and must be
shown as unavailable; protocol mocks are never reported as a real E2E run.
`democtl` verifies the SoulX checkout commit and model artifact before starting
the upstream server. HTTP/real executor mode never accepts this UI confirmation
as a safety-gate bypass.

Heavy services can use separate environments:

```bash
python -m pip install -e ".[qwen]"
python -m pip install -e ".[tts]"
```

Copy `.env.example` to `.env`, set local model/service paths, and follow
`docs/startup.md`. `scripts/start_demo.sh` starts only this repository's
ports; never point it at or stop the production 8007 stack.

## Planner

`INTENT_CLASSIFIER=fast_prompt` is the default. Serial task classification uses
at most two constrained Omni calls; parallel planning uses one whole-query Omni
call. Both use the already-active Qwen3-Omni engine. Head training is postponed:
without explicit `OMNI_INTENT_HEAD_ENABLED=1` and an artifact, the factory
automatically stays on prompt mode. No Qwen3-8B sidecar is supported.

## Evaluation

The 6478 CMTF set is eval-only. Training, feature extraction and formal
evaluation are currently postponed; demo startup never reads it.

Reports include hierarchical accuracy, parameter semantics, multi-intent
completeness/order, dangerous false-call rate, and available latency
milestones. Historical scores are comparisons, not results for this
implementation; do not claim accuracy until the real planner and private
dataset have run.
