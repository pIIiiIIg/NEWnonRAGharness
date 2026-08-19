# Latency-first classifier regression

Real fixed sample: n=100 (warmup=3); Qwen3-Omni prompt engine and Qwen3-8B Intent Head. Sequential client concurrency=1.

| Mode | p50 ms | p90 ms | p95 ms | QPS | fallback | errors |
|---|---:|---:|---:|---:|---:|---:|
| legacy_prompt | 4686.10 | 5051.15 | 5133.01 | 0.213 | 0.0% | 0 |
| fast_prompt | 1575.63 | 3590.13 | 3650.70 | 0.529 | 0.0% | 0 |
| head_only | 20.79 | 22.82 | 23.73 | 46.893 | 0.0% | 0 |
| hybrid | 1386.61 | 3290.58 | 3681.20 | 0.764 | 66.0% | 0 |

## Gates

- Head-only p50 < 50 ms: **True**.
- Fast prompt at least 40% below legacy p50: **True** (66.4% reduction).
- Hybrid high-confidence EOS-visible p50 < 100 ms: **True**.
- Hybrid fallback triggers: superclass 41, Toolset 10, tool 15.

EOS-visible hybrid timing uses a real completed Head/prompt result from an identical stable partial immediately before EOS; no classifier mock is used.
SoulX itself was unavailable, so partial stability is replayed from fixed text.
