# Latency-first classifier

The shared factory in `src/server/classifier_factory.py` exposes two adapters:

- `build_serial_classifier`: task-local `ClassificationPath`; the serial
  splitter remains outside the classifier.
- `build_parallel_classifier`: untouched whole-query `ParallelPlan`; obvious
  multi-intent queries fall back to the existing one-shot planner and never
  invoke a splitter.

Production defaults to Head-first hybrid classification. Each Head decision is
calibrated with optional per-level logistic scale/bias, then compared with
configurable per-level thresholds. Low confidence, malformed paths, Head
errors, and parallel multi-intent hints record a `fallback_reason`.

`INTENT_PROMPT_MODE=fast` uses two bounded requests: joint L0/superclass, then
joint Toolset/tool/arguments with only the selected superclass's static
taxonomy children. It injects no schemas and uses no retrieval. `legacy`
retains the original four-request classifier for A/B measurements.

Realtime sessions submit stable SoulX partials to a session-local debounced
speculation manager. Generation and turn IDs fence stale results. EOS reuses a
fresh sufficiently similar result or cancels it and recomputes. Emitted
classification payloads distinguish wall latency from EOS-visible latency.

See `eval/results/latency-first-20260819-n100/` for the real fixed-sample
Qwen3-Omni/Qwen3-8B latency run. SoulX was unavailable, so that run replayed
the identical final text as a stable partial; it did not mock either classifier.
