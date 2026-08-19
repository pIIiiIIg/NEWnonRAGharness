# Math-CMTF framework delivery report

## Result status

Implementation is complete for the shared authorization frontier, full Head
posterior/logit contract, calibrated evidence adjustment, risk gate, reproducible
taxonomy optimizer, stable mapping migration, serial/parallel integration boundaries,
typed parameters, evaluator and tests.

No new model inference is represented here. The only numeric artifacts are:

1. the existing real fixed 100-query latency cache; and
2. the historical 6474-scorable CMTF scoreboard, explicitly labeled historical.

The 6478 Prompt run remained paused. No mock row is presented as real.

## Formula and authorization

`score = log(P_head(t|q)) + alpha*CMTF + beta*RouterCue - gamma*Risk`.

The authorization set is the capped static taxonomy descendants of classes inside
the calibrated posterior margin. CMTF and router cannot inject an outside tool.
Dangerous tools use a higher score threshold and typed parameter compilation runs
only after tool selection.

## Real latency reference (n=100, pre-frontier)

| mode | p50 | p90 | p95 | fallback |
|---|---:|---:|---:|---:|
| legacy Prompt | 4686.10 ms | 5051.15 ms | 5133.01 ms | 0% |
| fast 2-call Prompt | 1575.63 ms | 3590.13 ms | 3650.70 ms | 0% |
| Head only | 20.79 ms | 22.82 ms | 23.73 ms | 0% |
| hybrid | 1386.61 ms | 3290.58 ms | 3681.20 ms | 66% |

The 66% value is the baseline to reduce, not a claimed post-migration result.

## Historical ablation (not a new result)

| stage | tool execution | parameter semantic |
|---|---:|---:|
| raw | 83.77% | 40.45% |
| +CMTF | 86.69% | 50.00% |
| +router | 97.57% | 53.66% |
| +typed param | 97.34% | 85.96% |

These use the historical scorer. New typed-schema semantics must be reported
separately when real prediction rows are available.

## Taxonomy

The optimizer compares 10, each K from 25 through 35, and original 96 nonempty
Toolsets, using train+calibration only. It minimizes cross-class confusion,
imbalance, candidate size/latency proxy, hardware crossings and dangerous-domain
crossings. Strict holdout input raises an error.

No medium K is selected in this report because the real Head train+calibration
prediction artifact was not available locally. Choosing 32 (or any other K) without
those edges would violate the requested no-guessing rule. The deterministic
optimizer is ready to run as soon as that artifact is mounted.

The mapping migration keeps stable Tool and Toolset IDs while correcting obvious
`system` catch-all assignments for display, audio, shade/body and energy.

## Serial and parallel

- Serial keeps splitter-produced task-local queries.
- Parallel keeps whole-query one-shot planning and does not invoke a splitter.
- Parallel CMTF/router sees only each task's `evidence` and authorized Toolset.
- Typed parameter compilation sees task-local text/evidence, preventing cross-task
  value and position contamination.

## Verification

An isolated H20 copy at `/tmp/newnonrag-math-cmtf-20260819` passed:

- `compileall` for `src tests tools training eval`;
- 43 unit tests (one unrelated fallback-DSL fixture skip);
- Ruff with no findings.

This validation started no server process, so there was no PID to stop. It did
not touch port 8007. A new post-frontier model latency run remains unreported
because no calibrated full-posterior Head artifact was available; the existing
real n=100 baseline above is retained without relabeling it as a new result.
