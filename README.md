# NEWnonRAGharness

Non-RAG full-duplex vehicle intent demo. This branch's server path is:

`SoulX → one-shot structured multi-intent plan → DAG/resource-aware parallel
Agenda → per-task lazy schema/validation → external receipts → Qwen3-Omni →
TTS`.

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
Hybrid Head execution uses `NonRAGDecisionFrontier`: complete calibrated
posteriors define a capped static authorization set, then candidate-only
CMTF/router scoring and tool-specific typed parameter compilation run. See
`docs/cmtf-math.md`.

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

## Branch comparison and running

- `feat/non-rag-intent-demo`: conservative splitter followed by a strictly
  serial Agenda; use it as the unchanged baseline.
- `feat/parallel-nonsplit-agenda`: one planning/classification call over the
  complete Query, parallel DAG scheduling, resource locks, isolated lazy
  schemas, and per-task `doing/done/failed` receipts.

Run either implementation by checking out that branch and using the same
install/start commands. For this branch:

```bash
git switch feat/parallel-nonsplit-agenda
python -m pip install -e ".[dev]"
bash scripts/start_demo.sh
```

`AGENDA_UI_EVENTS=all` emits both `parallel.batch` and complete Agenda state
events. Set it to `batch` or `state` to select one UI strategy. The realtime
websocket remains on 8860 by default and does not touch port 8007.

Heavy services can use separate environments:

```bash
python -m pip install -e ".[qwen]"
python -m pip install -e ".[tts]"
```

Copy `.env.example` to `.env`, set local model/service paths, and follow
`docs/startup.md`. `scripts/start_demo.sh` starts only this repository's
ports; never point it at or stop the production 8007 stack.

## Planner

`INTENT_CLASSIFIER=prompt` calls an OpenAI-compatible Qwen endpoint once per
complete user Query and validates the returned tool hierarchy and DAG before
execution. The serial branch still supports its hierarchical prompt/head
classifiers; the head sidecar is intentionally rejected on this branch because
it does not emit multi-task plans.

## Evaluation

Private CMTF data stays outside this repository:

```bash
PYTHONPATH=src python eval/run_classifier.py \
  --dataset /private/cmtf.jsonl \
  --output eval/results/prompt.jsonl
PYTHONPATH=src python eval/evaluate.py \
  --predictions eval/results/prompt.jsonl \
  --output eval/results/prompt.metrics.json
```

Reports include hierarchical accuracy, parameter semantics, multi-intent
completeness/order, dangerous false-call rate, and available latency
milestones. Historical scores are comparisons, not results for this
implementation; do not claim accuracy until the real planner and private
dataset have run.
