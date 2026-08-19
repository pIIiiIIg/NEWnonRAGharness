from __future__ import annotations

import asyncio
import json
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from intent.interfaces import (
    ClassificationPath,
    IntentLevel,
    LevelDecision,
    ParallelPlan,
)
from intent.latency_classifier import (
    FastTwoCallPromptClassifier,
    HybridIntentClassifier,
    ParallelHybridClassifier,
    SpeculativeClassificationManager,
)
from intent.prompt_classifier import PromptClassifier
from intent.taxonomy import StaticTaxonomy


def taxonomy() -> StaticTaxonomy:
    return StaticTaxonomy(
        {
            "integrity": {"declared_tool_count": 2},
            "superclasses": [{"id": "climate", "label": "温控"}],
            "toolsets": [
                {"id": "ac", "label": "空调", "superclass_id": "climate"}
            ],
            "tools": [
                {"id": "ac_switch", "label": "空调开关", "toolset_id": "ac"},
                {
                    "id": "ac_temperature",
                    "label": "空调温度",
                    "toolset_id": "ac",
                },
            ],
        }
    )


def path(query: str, confidence: float = 0.99) -> ClassificationPath:
    rows = (
        (IntentLevel.L0, "tool", 3),
        (IntentLevel.SUPERCLASS, "climate", 1),
        (IntentLevel.TOOLSET, "ac", 1),
        (IntentLevel.TOOL, "ac_switch", 2),
    )
    return ClassificationPath(
        query,
        tuple(
            LevelDecision(level, selected, confidence, count, 1.0)
            for level, selected, count in rows
        ),
    )


class FakeClassifier:
    def __init__(self, result: ClassificationPath, delay: float = 0) -> None:
        self.taxonomy = taxonomy()
        self.result = result
        self.delay = delay
        self.calls: list[str] = []

    async def classify(self, query: str) -> ClassificationPath:
        self.calls.append(query)
        if self.delay:
            await asyncio.sleep(self.delay)
        return ClassificationPath(query, self.result.decisions)


class FakePlanner:
    def __init__(self) -> None:
        self.taxonomy = taxonomy()
        self.calls: list[str] = []

    async def classify(self, query: str) -> ParallelPlan:
        self.calls.append(query)
        return ParallelPlan(query, ())


class LatencyClassifierTests(unittest.IsolatedAsyncioTestCase):
    async def test_fast_prompt_has_two_call_ceiling_and_arguments(self) -> None:
        calls: list[str] = []

        async def complete(prompt: str) -> str:
            calls.append(prompt)
            if '"classes"' in prompt:
                return '{"l":"l1","lc":0.98,"c":"c0","cc":0.97}'
            return '{"s":"s0","sc":0.96,"t":"t0_1","tc":0.95,"a":{"value":22}}'

        classifier = FastTwoCallPromptClassifier(taxonomy(), complete)
        result = await classifier.classify("空调温度设为22度")
        self.assertEqual(len(calls), 2)
        self.assertEqual(classifier.last_call_count, 2)
        self.assertEqual(result.tool_id, "ac_temperature")
        self.assertEqual(result.decisions[-1].raw["arguments"], {"value": 22})

    async def test_low_confidence_head_falls_back_with_reason(self) -> None:
        head = FakeClassifier(path("空调", 0.4))
        prompt = FakeClassifier(path("空调", 0.99))
        classifier = HybridIntentClassifier(
            head,
            prompt,
            thresholds={level: 0.8 for level in IntentLevel},
        )
        result = await classifier.classify("空调")
        self.assertEqual(result.source, "prompt_fallback")
        self.assertIn("low_confidence:l0", result.fallback_reason or "")
        self.assertEqual(classifier.fallback_count, 1)

    async def test_partial_hit_is_reused_at_eos(self) -> None:
        base = FakeClassifier(path("打开空调"))
        manager = SpeculativeClassificationManager(base, debounce_ms=0)
        manager.submit_partial("turn-1", "打开空调")
        await asyncio.sleep(0.01)
        result = await manager.finalize("turn-1", "打开空调", time.perf_counter())
        self.assertTrue(result.speculative_reused)
        self.assertEqual(result.eos_visible_latency_ms, 0.0)
        self.assertEqual(base.calls, ["打开空调"])

    async def test_partial_expiry_recomputes(self) -> None:
        base = FakeClassifier(path("打开空调"))
        manager = SpeculativeClassificationManager(base, debounce_ms=0, ttl_ms=0)
        manager.submit_partial("turn-1", "打开空调")
        await asyncio.sleep(0.01)
        result = await manager.finalize("turn-1", "打开空调", time.perf_counter())
        self.assertFalse(result.speculative_reused)
        self.assertEqual(base.calls, ["打开空调", "打开空调"])

    async def test_cancel_discards_stale_partial(self) -> None:
        base = FakeClassifier(path("打开空调"), delay=0.03)
        manager = SpeculativeClassificationManager(base, debounce_ms=0)
        manager.submit_partial("turn-1", "打开空调")
        await asyncio.sleep(0)
        manager.cancel()
        result = await manager.finalize("turn-2", "关闭空调", time.perf_counter())
        self.assertFalse(result.speculative_reused)
        self.assertEqual(base.calls[-1], "关闭空调")

    async def test_concurrent_sessions_are_isolated(self) -> None:
        base = FakeClassifier(path("空调"))
        first = SpeculativeClassificationManager(base, debounce_ms=0)
        second = SpeculativeClassificationManager(base, debounce_ms=0)
        first.submit_partial("a", "打开空调")
        second.submit_partial("b", "关闭空调")
        await asyncio.sleep(0.01)
        left, right = await asyncio.gather(
            first.finalize("a", "打开空调"),
            second.finalize("b", "关闭空调"),
        )
        self.assertEqual(left.query, "打开空调")
        self.assertEqual(right.query, "关闭空调")
        self.assertTrue(left.speculative_reused and right.speculative_reused)

    async def test_parallel_adapter_preserves_whole_query_and_fallback(self) -> None:
        head = FakeClassifier(path("打开空调"))
        planner = FakePlanner()
        classifier = ParallelHybridClassifier(
            head,
            planner,
            thresholds={level: 0.8 for level in IntentLevel},
        )
        single = await classifier.classify("打开空调")
        self.assertEqual(single.query, "打开空调")
        self.assertEqual(single.tasks[0].query, "打开空调")
        self.assertEqual(planner.calls, [])
        multi_query = "打开空调，然后调高温度"
        multi = await classifier.classify(multi_query)
        self.assertEqual(multi.query, multi_query)
        self.assertEqual(planner.calls, [multi_query])
        self.assertEqual(multi.fallback_reason, "multi_intent_hint")

    async def test_legacy_prompt_mode_remains_four_stage(self) -> None:
        calls: list[str] = []

        async def complete(prompt: str) -> str:
            calls.append(prompt)
            if "level=l0" in prompt:
                selected = "tool"
            elif "level=superclass" in prompt:
                selected = "climate"
            elif "level=toolset" in prompt:
                selected = "ac"
            else:
                selected = "ac_switch"
            return json.dumps({"id": selected, "confidence": 0.99})

        result = await PromptClassifier(taxonomy(), complete).classify("打开空调")
        self.assertEqual(result.tool_id, "ac_switch")
        self.assertEqual(len(calls), 4)


if __name__ == "__main__":
    unittest.main()
