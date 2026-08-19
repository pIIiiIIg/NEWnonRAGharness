# NEWnonRAGharness

Non-RAG full-duplex vehicle intent demo. The default server path is:

`SoulX → constrained intent classifier → serial Task Agenda → one-tool schema
load → parameter validation → external execution receipt → Qwen3-Omni → TTS`.

The runtime never invokes BM25, vector search, card retrieval, or top-k tool
selection. Candidate sets are deterministic children of a versioned static
taxonomy.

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

Heavy services can use separate environments:

```bash
python -m pip install -e ".[qwen]"
python -m pip install -e ".[tts]"
```

Copy `.env.example` to `.env`, set local model/service paths, and follow
`docs/startup.md`. `scripts/start_demo.sh` starts only this repository's
ports; never point it at or stop the production 8007 stack.

## Classifiers

- `INTENT_CLASSIFIER=prompt` (default) calls an OpenAI-compatible Qwen endpoint
  independently at each constrained hierarchy level.
- `INTENT_CLASSIFIER=head` calls the trained sidecar from
  `training/intent_head/`.

Both produce the same `ClassificationPath` and use the same Agenda, schema,
parameter, executor, receipt, Qwen, and TTS code.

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

Repeat with `INTENT_CLASSIFIER=head`. Reports include hierarchical accuracy,
parameter semantics, multi-intent completeness/order, dangerous false-call
rate, and available latency milestones. Historical scores are comparisons,
not results for this implementation; do not claim accuracy until the real
classifier and private dataset have run.
