"""Real fixed-sample latency benchmark for classifier modes."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from intent.decision_frontier import FrontierPolicy, NonRAGDecisionFrontier
from intent.head_classifier import QwenIntentHeadClassifier
from intent.interfaces import IntentLevel
from intent.latency_classifier import (
    FastTwoCallPromptClassifier,
    HybridIntentClassifier,
    SpeculativeClassificationManager,
)
from intent.prompt_classifier import PromptClassifier
from intent.taxonomy import StaticTaxonomy


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def stable_select(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[f"{row.get('set')}/{row.get('tool_family')}"].append(row)
    for group in buckets.values():
        group.sort(
            key=lambda row: hashlib.sha256(
                str(row["sample_id"]).encode("utf-8")
            ).hexdigest()
        )
    selected: list[dict[str, Any]] = []
    offset = 0
    while len(selected) < limit:
        progressed = False
        for key in sorted(buckets):
            if offset < len(buckets[key]):
                selected.append(buckets[key][offset])
                progressed = True
                if len(selected) == limit:
                    break
        if not progressed:
            break
        offset += 1
    return selected


class AgentEngineCompletion:
    def __init__(self, url: str, timeout: float = 120) -> None:
        self.url = url
        self.timeout = timeout

    async def __call__(self, prompt: str) -> str:
        import websockets

        pieces: list[str] = []
        async with websockets.connect(
            self.url, max_size=32 << 20, open_timeout=self.timeout
        ) as ws:
            await ws.send(
                json.dumps(
                    {
                        "type": "session.start",
                        "instructions": (
                            "你是严格受约束的车载意图分类器。只输出请求格式的JSON，"
                            "不解释，不使用候选外ID。"
                        ),
                    },
                    ensure_ascii=False,
                )
            )
            ready = json.loads(await asyncio.wait_for(ws.recv(), self.timeout))
            if ready.get("type") != "ready":
                raise RuntimeError(f"unexpected engine handshake:{ready}")
            await ws.send(json.dumps({"type": "step", "suffix": prompt}, ensure_ascii=False))
            while True:
                event = json.loads(await asyncio.wait_for(ws.recv(), self.timeout))
                if event.get("type") == "delta":
                    pieces.append(str(event.get("text") or ""))
                elif event.get("type") == "step_done":
                    text = str(event.get("text") or "".join(pieces)).strip()
                    break
                elif event.get("type") == "error":
                    raise RuntimeError(str(event))
            await ws.send(json.dumps({"type": "finish"}))
            while True:
                event = json.loads(await asyncio.wait_for(ws.recv(), self.timeout))
                if event.get("type") == "turn_done":
                    break
        return text


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(quantile * len(ordered)) - 1)]


def distribution(values: Iterable[float]) -> dict[str, Any]:
    data = list(values)
    return {
        "n": len(data),
        "mean": statistics.fmean(data) if data else None,
        "p50": percentile(data, 0.50),
        "p90": percentile(data, 0.90),
        "p95": percentile(data, 0.95),
    }


async def measure_direct(
    name: str, classifier: Any, rows: list[dict[str, Any]], warmup: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    for row in rows[:warmup]:
        try:
            await classifier.classify(str(row["query"]))
        except Exception:
            pass
    measured = rows[warmup:]
    records: list[dict[str, Any]] = []
    wall_started = time.perf_counter()
    for index, row in enumerate(measured, 1):
        started = time.perf_counter()
        try:
            result = await classifier.classify(str(row["query"]))
            error = None
            source = getattr(result, "source", None)
            fallback_reason = getattr(result, "fallback_reason", None)
            confidences = {
                decision.level.value: decision.confidence
                for decision in result.decisions
            }
        except Exception as exc:
            error = f"{type(exc).__name__}:{exc}"
            source = None
            fallback_reason = None
            confidences = {}
        elapsed = (time.perf_counter() - started) * 1000
        records.append(
            {
                "sample_id": row["sample_id"],
                "mode": name,
                "wall_latency_ms": elapsed,
                "eos_visible_latency_ms": elapsed,
                "source": source,
                "fallback_reason": fallback_reason,
                "confidences": confidences,
                "error": error,
            }
        )
        print(f"{name} {index}/{len(measured)} error={error}", flush=True)
    wall = time.perf_counter() - wall_started
    return records, {
        "mode": name,
        "wall_latency_ms": distribution(
            row["wall_latency_ms"] for row in records if not row["error"]
        ),
        "eos_visible_latency_ms": distribution(
            row["eos_visible_latency_ms"] for row in records if not row["error"]
        ),
        "qps": len(records) / wall if wall else None,
        "errors": sum(bool(row["error"]) for row in records),
        "fallback_count": sum(row["source"] == "prompt_fallback" for row in records),
        "fallback_ratio": (
            sum(row["source"] == "prompt_fallback" for row in records) / len(records)
            if records
            else None
        ),
    }


async def measure_speculative_hybrid(
    classifier: HybridIntentClassifier,
    rows: list[dict[str, Any]],
    warmup: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    measured = rows[warmup:]
    records: list[dict[str, Any]] = []
    wall_started = time.perf_counter()
    for index, row in enumerate(measured, 1):
        manager = SpeculativeClassificationManager(
            classifier,
            debounce_ms=0,
            min_chars=1,
            ttl_ms=5000,
            similarity_threshold=0.99,
        )
        text = str(row["query"])
        turn_id = f"latency-{index}"
        classification_started = time.perf_counter()
        manager.submit_partial(turn_id, text)
        task = manager._task
        if task is not None:
            try:
                await task
            except Exception:
                pass
        eos_at = time.perf_counter()
        try:
            result = await manager.finalize(turn_id, text, eos_at)
            error = None
            source = result.source
            fallback_reason = result.fallback_reason
            eos_visible = result.eos_visible_latency_ms
            reused = result.speculative_reused
            confidences = {
                decision.level.value: decision.confidence
                for decision in result.decisions
            }
        except Exception as exc:
            error = f"{type(exc).__name__}:{exc}"
            source = None
            fallback_reason = None
            eos_visible = (time.perf_counter() - eos_at) * 1000
            reused = False
            confidences = {}
        records.append(
            {
                "sample_id": row["sample_id"],
                "mode": "hybrid",
                "wall_latency_ms": (time.perf_counter() - classification_started) * 1000,
                "eos_visible_latency_ms": eos_visible,
                "source": source,
                "fallback_reason": fallback_reason,
                "speculative_reused": reused,
                "confidences": confidences,
                "error": error,
            }
        )
        print(f"hybrid {index}/{len(measured)} source={source} error={error}", flush=True)
    wall = time.perf_counter() - wall_started
    valid = [row for row in records if not row["error"]]
    high = [row for row in valid if row["source"] == "head"]
    fallback_by_level = Counter(
        str(row["fallback_reason"]).split(":", 2)[1]
        for row in valid
        if row.get("fallback_reason")
        and str(row["fallback_reason"]).startswith("low_confidence:")
    )
    return records, {
        "mode": "hybrid",
        "wall_latency_ms": distribution(row["wall_latency_ms"] for row in valid),
        "eos_visible_latency_ms": distribution(
            float(row["eos_visible_latency_ms"]) for row in valid
        ),
        "high_confidence_eos_visible_latency_ms": distribution(
            float(row["eos_visible_latency_ms"]) for row in high
        ),
        "qps": len(records) / wall if wall else None,
        "errors": sum(bool(row["error"]) for row in records),
        "fallback_count": sum(row["source"] == "prompt_fallback" for row in valid),
        "fallback_ratio": (
            sum(row["source"] == "prompt_fallback" for row in valid) / len(valid)
            if valid
            else None
        ),
        "fallback_by_level": dict(fallback_by_level),
        "speculative_reuse_ratio": (
            sum(row["speculative_reused"] for row in valid) / len(valid)
            if valid
            else None
        ),
    }


def render_report(summary: dict[str, Any]) -> str:
    hybrid = next(
        (row for row in summary["modes"] if row["mode"] == "hybrid"), {}
    )
    lines = [
        "# Latency-first classifier regression",
        "",
        f"Real fixed sample: n={summary['scope']['measured_n']} "
        f"(warmup={summary['scope']['warmup']}); Qwen3-Omni prompt engine and "
        "Qwen3-8B Intent Head. Sequential client concurrency=1.",
        "",
        "| Mode | p50 ms | p90 ms | p95 ms | QPS | fallback | errors |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for metric in summary["modes"]:
        latency = metric["wall_latency_ms"]
        formatted = {
            key: f"{latency[key]:.2f}" if latency[key] is not None else "n/a"
            for key in ("p50", "p90", "p95")
        }
        lines.append(
            f"| {metric['mode']} | {formatted['p50']} | {formatted['p90']} | "
            f"{formatted['p95']} | {metric['qps']:.3f} | "
            f"{100 * (metric.get('fallback_ratio') or 0):.1f}% | "
            f"{metric['errors']} |"
        )
    lines.extend(
        [
            "",
            "## Gates",
            "",
            f"- Head-only p50 < 50 ms: **{summary['gates']['head_p50_under_50']}**.",
            "- Fast prompt at least 40% below legacy p50: "
            f"**{summary['gates']['fast_prompt_40pct_better']}** "
            f"({100 * summary['gates']['fast_prompt_reduction']:.1f}% reduction).",
            "- Hybrid high-confidence EOS-visible p50 < 100 ms: "
            f"**{summary['gates']['hybrid_high_eos_p50_under_100']}**.",
            "- Hybrid fallback triggers by level: "
            f"{hybrid.get('fallback_by_level', {})}.",
            "",
            "EOS-visible hybrid timing uses a real completed Head/prompt result from an "
            "identical stable partial immediately before EOS; no classifier mock is used.",
            "SoulX itself was unavailable, so partial stability is replayed from fixed text.",
        ]
    )
    return "\n".join(lines) + "\n"


async def run(args: argparse.Namespace) -> None:
    all_rows = stable_select(read_jsonl(args.manifest), args.limit + args.warmup)
    taxonomy = StaticTaxonomy.from_path(args.data / "tool_taxonomy.json")
    completion = AgentEngineCompletion(args.engine_ws, args.timeout)
    head = QwenIntentHeadClassifier(
        taxonomy, args.head_url, timeout_seconds=args.timeout, min_confidence=0.0
    )
    frontier = None
    if args.calibration_config is not None:
        fitted = json.loads(args.calibration_config.read_text(encoding="utf-8"))
        policy_values = fitted["frontier_policy"]
        policy = FrontierPolicy(
            **{
                key: value
                for key, value in policy_values.items()
                if key in FrontierPolicy.__dataclass_fields__
            }
        )
        frontier = NonRAGDecisionFrontier(
            taxonomy,
            policy,
            class_mapping=fitted.get("taxonomy_mapping", {}),
        )
    legacy = PromptClassifier(taxonomy, completion, min_confidence=0.0)
    fast = FastTwoCallPromptClassifier(taxonomy, completion, min_confidence=0.0)
    hybrid = HybridIntentClassifier(
        head,
        fast,
        thresholds={level: args.head_threshold for level in IntentLevel},
        frontier=frontier,
    )
    requested = {
        item.strip() for item in args.modes.split(",") if item.strip()
    }

    all_records: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    for name, classifier in (
        ("legacy_prompt", legacy),
        ("fast_prompt", fast),
        ("head_only", head),
    ):
        if name not in requested:
            continue
        records, metric = await measure_direct(
            name, classifier, all_rows, args.warmup
        )
        all_records.extend(records)
        metrics.append(metric)
    if "hybrid" in requested:
        records, metric = await measure_speculative_hybrid(
            hybrid, all_rows, args.warmup
        )
        all_records.extend(records)
        metrics.append(metric)

    by_name = {row["mode"]: row for row in metrics}
    legacy_p50 = by_name.get("legacy_prompt", {}).get("wall_latency_ms", {}).get("p50")
    fast_p50 = by_name.get("fast_prompt", {}).get("wall_latency_ms", {}).get("p50")
    head_p50 = by_name.get("head_only", {}).get("wall_latency_ms", {}).get("p50")
    hybrid_eos = by_name.get("hybrid", {}).get(
        "high_confidence_eos_visible_latency_ms", {}
    ).get("p50")
    reduction = (
        (legacy_p50 - fast_p50) / legacy_p50
        if legacy_p50 is not None and fast_p50 is not None and legacy_p50
        else 0.0
    )
    summary = {
        "status": "real_fixed_sample_latency",
        "scope": {
            "available": 6478,
            "measured_n": args.limit,
            "warmup": args.warmup,
            "selection": "stable stratified SHA256 round-robin",
            "sample_ids": [row["sample_id"] for row in all_rows[args.warmup :]],
            "concurrency": 1,
            "head_threshold": args.head_threshold,
            "engine_ws": args.engine_ws,
            "head_url": args.head_url,
            "soulx_partial_source": "unavailable; stable final text replayed as partial",
        },
        "modes": metrics,
        "gates": {
            "head_p50_under_50": head_p50 is not None and head_p50 < 50,
            "fast_prompt_reduction": reduction,
            "fast_prompt_40pct_better": reduction >= 0.40,
            "hybrid_high_eos_p50_under_100": (
                hybrid_eos is not None and hybrid_eos < 100
            ),
        },
        "limits": [
            "Latency-only fixed sample; no 6478-row accuracy run.",
            "SoulX listener unavailable, so real acoustic partial timing is not measured.",
            "No executor, response LLM, or TTS latency is included.",
        ],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "latency.rows.jsonl").write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in all_records
        ),
        encoding="utf-8",
    )
    (args.output / "latency.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output / "REPORT.md").write_text(
        render_report(summary), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--engine-ws", required=True)
    parser.add_argument("--head-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--head-threshold", type=float, default=0.80)
    parser.add_argument("--calibration-config", type=Path)
    parser.add_argument(
        "--modes",
        default="legacy_prompt,fast_prompt,head_only,hybrid",
    )
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
