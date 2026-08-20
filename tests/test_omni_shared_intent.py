from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from intent.head_classifier import SharedOmniIntentHeadClassifier
from intent.taxonomy import StaticTaxonomy
from nonrag_streaming.omni_intent_head import HiddenStateAccumulator


def taxonomy() -> StaticTaxonomy:
    return StaticTaxonomy(
        {
            "integrity": {"declared_tool_count": 1},
            "superclasses": [{"id": "climate", "label": "Climate"}],
            "toolsets": [
                {"id": "ac", "label": "AC", "superclass_id": "climate"}
            ],
            "tools": [{"id": "ac_on", "label": "On", "toolset_id": "ac"}],
        }
    )


class FakeEngine:
    def __init__(self) -> None:
        self.calls = []

    async def classify_intent(self, query, *, partial=False, turn_id=None):
        self.calls.append((query, partial, turn_id))
        return {
            "decisions": [
                {
                    "level": "l0",
                    "id": "tool",
                    "confidence": 0.9,
                    "posteriors": {
                        "conversation": 0.05,
                        "subagent": 0.05,
                        "tool": 0.9,
                    },
                },
                {
                    "level": "superclass",
                    "id": "climate",
                    "confidence": 1.0,
                    "posteriors": {"climate": 1.0},
                },
                {
                    "level": "toolset",
                    "id": "ac",
                    "confidence": 1.0,
                    "posteriors": {"ac": 1.0},
                },
                {
                    "level": "tool",
                    "id": "ac_on",
                    "confidence": 1.0,
                    "posteriors": {"ac_on": 1.0},
                },
            ]
        }


class SharedOmniIntentTests(unittest.IsolatedAsyncioTestCase):
    async def test_shared_classifier_uses_engine_and_partial_mode(self) -> None:
        engine = FakeEngine()
        classifier = SharedOmniIntentHeadClassifier(taxonomy(), engine)
        final = await classifier.classify("打开空调")
        partial = await classifier.classify_partial("turn-a", "打开空")
        self.assertEqual(final.tool_id, "ac_on")
        self.assertEqual(partial.source, "omni_shared_head")
        self.assertEqual(
            engine.calls,
            [("打开空调", False, None), ("打开空", True, "turn-a")],
        )

    async def test_hidden_pool_shape_dtype_and_generation_fence(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        accumulator = HiddenStateAccumulator()
        generation = accumulator.reset()
        accumulator.add(torch.ones((1, 2, 4), dtype=torch.bfloat16))
        accumulator.add(torch.full((1, 1, 4), 4, dtype=torch.float16))
        pooled = accumulator.snapshot(generation)
        self.assertEqual(tuple(pooled.shape), (4,))
        self.assertEqual(pooled.dtype, torch.float32)
        self.assertTrue(torch.allclose(pooled, torch.full((4,), 2.0)))
        accumulator.reset()
        with self.assertRaisesRegex(RuntimeError, "stale"):
            accumulator.snapshot(generation)


if __name__ == "__main__":
    unittest.main()
