# Math-CMTF calibrated product report

## Scope and provenance

This report contains a new real Qwen3-8B Head run on NVIDIA H20, not the
historical 91/97 result and not mock data. The source is the existing CMTF
6096+367 Head corpus. A deterministic SHA-256, normalized-query-grouped,
per-tool split produced 5,389 train, 663 calibration, and 409 strict-holdout
rows. Sample-ID and normalized-query overlap are both zero. The strict holdout
was not used for temperature, taxonomy, weight, margin, risk, or fallback
selection.

The full-vocabulary artifact emits logits and posteriors for 3 L0 classes,
10 superclasses, 96 Toolsets, and 546 tools. Reproducibility hashes and model
settings are in `split_metadata.json` and `head_artifact_metadata.json`.

## Selected taxonomy and calibration

Calibration selected **K=35**, rather than current K=10 or original K=96.
At the selected taxonomy comparison point it achieved 81.75% calibration tool
accuracy, 5 fixes / 1 break, 70% deterministic paired-intent completeness,
and 11.69 mean bounded candidates. The fitted frontier is:

`log P_head(t|q) + 1.0*CMTF + 0.75*RouterCue - 1.0*Risk`

with class-posterior margin 0.18, at most 3 classes and 12 tools, normal/risky
score gates both -1.5, and temperatures L0=0.50, L1=0.55, L2=0.65,
tool=0.65. Calibration satisfied fix > break (9 > 3) and reduced dangerous
false calls (no increase).

## Strict holdout (n=409)

| stage | L1 | L2 | tool cumulative | tool accepted | param semantic | dangerous false call | fallback |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw Head | 74.33% | 74.82% | 53.06% | 53.06% | 0.00% | 17.36% | 0.00% |
| +frontier/CMTF | 63.33% | 68.70% | 51.59% | 64.13% | 0.00% | 7.82% | 19.56% |
| +router | 63.33% | 68.70% | 51.59% | 64.13% | 0.00% | 7.82% | 19.56% |
| +typed param | 63.33% | 68.70% | 51.59% | 64.13% | 22.00% | 7.82% | 19.56% |

Oracle L1/L2/tool are 56.97% / 65.53% / 100%. Oracle-tool typed parameter
semantic accuracy is 58.68%, which identifies parameter inference—not tool
selection—as a remaining major breakpoint.

The holdout result is mixed and is reported without retuning: accepted-call
tool accuracy improves by 11.08 percentage points and dangerous false calls
drop by 9.54 points, while cumulative tool accuracy drops by 1.47 points
because 80 rows abstain. The holdout frontier has 3 fixes / 9 breaks; therefore
the calibration fix>break constraint did not generalize. This is a release
warning, not hidden by changing holdout thresholds.

Fallback is 19.56%, a 70.4% reduction from the prior real 66% hybrid baseline,
slightly exceeding the earlier 66% reduction target. Prompt-fallback accuracy
must still be included before claiming an end-to-end cumulative accuracy gain.

## Real latency regression (fixed n=100)

The calibrated full-vocabulary Head measured p50/p90/p95
49.45/52.82/53.22 ms. Hybrid measured 51.83/1389.31/1633.49 ms with 12%
actual Prompt fallback and zero request errors. This fixed sample therefore
reduces fallback from the prior 66% to 12% (81.8% relative reduction).

Speculative identical-partial reuse was 100%, producing measured EOS-visible
latency of 0 ms after the replayed stable partial. SoulX was unavailable, so
this is not a real acoustic-EOS claim. No executor, response-LLM, or TTS
latency is included.

## Serial, parallel, and multi-intent

Twenty deterministic strict-holdout pairs (not native multi-intent labels)
produce 25% tool completeness for both serial task-local and parallel
whole-query-plus-task-evidence paths, 100% dependency-order correctness, and
0% detected cross-task parameter pollution. Parameter-semantic pair
completeness is 0%, so multi-intent parameter quality remains unacceptable.

Serial uses the splitter and classifies task-local text. Parallel does not call
the splitter; it plans the whole query once and passes task evidence into
candidate-only correction and typed parameter compilation.

## Artifact boundary

- `calibration.posterior.jsonl` and `strict_holdout.posterior.jsonl` contain
  complete calibrated per-level logits/posteriors.
- `confusion_graph.json` is built from train+calibration only.
- `taxonomy_comparison.json` records K=10, every K=25..35, and K=96.
- `strict_holdout.stages.jsonl`, `summary.json`, and `ablation.csv` are the
  final strict-holdout funnel.
- `data/math_cmtf_calibration.json` is the frozen production configuration.

The implementation remains non-RAG: no BM25, vector index, embedding search,
or retrieval engine is involved.
