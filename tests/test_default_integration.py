from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agenda.engine import ToolReceipt
from intent.interfaces import ParallelPlan, PlannedTask
from intent.parallel_planner import ParallelIntentPlanner
from intent.taxonomy import StaticTaxonomy
from server.defaults import IntegratedAgenda


def taxonomy_document() -> dict:
    return {
        "integrity": {"declared_tool_count": 3},
        "superclasses": [
            {"id": "climate", "label": "温控"},
            {"id": "system", "label": "系统"},
        ],
        "toolsets": [
            {"id": "ac", "label": "空调", "superclass_id": "climate"},
            {"id": "media", "label": "媒体", "superclass_id": "system"},
            {"id": "window", "label": "车窗", "superclass_id": "system"},
        ],
        "tools": [
            {"id": "ac_switch", "label": "空调", "toolset_id": "ac"},
            {"id": "music_play", "label": "音乐", "toolset_id": "media"},
            {"id": "window_move", "label": "车窗", "toolset_id": "window"},
        ],
    }


class FakeExecutor:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.active = 0
        self.maximum = 0

    async def execute(self, task, tool_id, arguments):
        self.calls.append(tool_id)
        self.active += 1
        self.maximum = max(self.maximum, self.active)
        await asyncio.sleep(0.01)
        self.active -= 1
        success = tool_id != "window_move"
        return ToolReceipt(
            task.id,
            success,
            {"tool_id": tool_id, "arguments": arguments},
            None if success else "jammed",
        )


class DefaultIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_demo_low_confidence_waits_for_explicit_confirmation(self) -> None:
        query = "可能把空调打开"
        taxonomy = StaticTaxonomy(taxonomy_document())
        classifier = type("Classifier", (), {"taxonomy": taxonomy})()
        plan = ParallelPlan(
            query,
            (
                PlannedTask(
                    "ac",
                    query,
                    "climate",
                    "ac",
                    "ac_switch",
                    confidence=0.2,
                    candidate_tool_ids=("ac_switch",),
                    class_path=("climate", "ac", "ac_switch"),
                ),
            ),
            needs_clarification=True,
            reason="low_confidence",
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "schemas").mkdir()
            (root / "schema_index.json").write_text(
                json.dumps({"schemas": {"ac_switch": "ac_switch.json"}}),
                encoding="utf-8",
            )
            (root / "schemas" / "ac_switch.json").write_text(
                json.dumps(
                    {
                        "tool_id": "ac_switch",
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    }
                ),
                encoding="utf-8",
            )
            executor = FakeExecutor()
            with (
                patch("server.defaults.data_directory", return_value=root),
                patch.dict(
                    "os.environ",
                    {"TOOL_EXECUTOR_MODE": "demo", "INTENT_MIN_CONFIDENCE": "0.55"},
                ),
            ):
                agenda = IntegratedAgenda(classifier, executor)
                events: list[dict] = []
                requested = asyncio.Event()

                async def collect() -> None:
                    async for event in agenda.run(query, plan):
                        events.append(event)
                        if event["type"] == "agenda.confirmation_required":
                            requested.set()

                running = asyncio.create_task(collect())
                await asyncio.wait_for(requested.wait(), 1)
                self.assertEqual(executor.calls, [])
                confirmation = next(
                    event
                    for event in events
                    if event["type"] == "agenda.confirmation_required"
                )
                self.assertEqual(
                    confirmation["classification_path"],
                    ["climate", "ac", "ac_switch"],
                )
                self.assertTrue(agenda.resolve_confirmation("ac", True))
                await running

        self.assertEqual(executor.calls, ["ac_switch"])
        receipt = next(event for event in events if event["type"] == "tool.receipt")
        self.assertTrue(receipt["success"])

    async def test_single_plan_call_parallel_partial_failure_and_context(self) -> None:
        query = "打开空调并播放音乐，同时关闭车窗"
        calls: list[str] = []

        async def complete(prompt: str) -> str:
            calls.append(prompt)
            return json.dumps(
                {
                    "tasks": [
                        {
                            "id": "ac",
                            "query": "打开空调",
                            "category": "climate",
                            "toolset": "ac",
                            "tool": "ac_switch",
                            "arguments": {},
                            "evidence": "打开空调",
                            "support_span": [0, 4],
                            "candidate_tools": ["ac_switch"],
                            "class_path": ["climate", "ac", "ac_switch"],
                            "depends_on": [],
                            "resources": ["hvac"],
                            "confidence": 0.99,
                        },
                        {
                            "id": "music",
                            "query": "播放音乐",
                            "category": "system",
                            "toolset": "media",
                            "tool": "music_play",
                            "arguments": {},
                            "evidence": "播放音乐",
                            "support_span": [5, 9],
                            "candidate_tools": ["music_play"],
                            "class_path": ["system", "media", "music_play"],
                            "depends_on": [],
                            "resources": ["audio"],
                            "confidence": 0.99,
                        },
                        {
                            "id": "window",
                            "query": "关闭车窗",
                            "category": "system",
                            "toolset": "window",
                            "tool": "window_move",
                            "arguments": {},
                            "evidence": "关闭车窗",
                            "support_span": [12, 16],
                            "candidate_tools": ["window_move"],
                            "class_path": ["system", "window", "window_move"],
                            "depends_on": [],
                            "resources": ["window"],
                            "confidence": 0.99,
                        },
                    ]
                },
                ensure_ascii=False,
            )

        taxonomy = StaticTaxonomy(taxonomy_document())
        planner = ParallelIntentPlanner(taxonomy, complete)
        plan = await planner.classify(query)
        self.assertEqual(len(calls), 1)
        self.assertIn(f"query={json.dumps(query, ensure_ascii=False)}", calls[0])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "schemas").mkdir()
            (root / "schema_index.json").write_text(
                json.dumps(
                    {
                        "schemas": {
                            tool_id: f"{tool_id}.json"
                            for tool_id in ("ac_switch", "music_play", "window_move")
                        }
                    }
                ),
                encoding="utf-8",
            )
            for tool_id in ("ac_switch", "music_play", "window_move"):
                (root / "schemas" / f"{tool_id}.json").write_text(
                    json.dumps(
                        {
                            "tool_id": tool_id,
                            "type": "object",
                            "properties": {},
                            "additionalProperties": False,
                        }
                    ),
                    encoding="utf-8",
                )
            executor = FakeExecutor()
            with patch("server.defaults.data_directory", return_value=root):
                agenda = IntegratedAgenda(planner, executor)
            events = [event async for event in agenda.run(query, plan)]

        self.assertEqual(executor.maximum, 3)
        self.assertEqual(len(calls), 1, "tasks must not be reclassified")
        batches = [event for event in events if event["type"] == "parallel.batch"]
        self.assertEqual(batches[0]["task_ids"], ["ac", "music", "window"])
        receipts = [event for event in events if event["type"] == "tool.receipt"]
        self.assertEqual({item["success"] for item in receipts}, {True, False})
        final_state = [event for event in events if event["type"] == "agenda.state"][-1]
        self.assertEqual(
            [task["status"] for task in final_state["tasks"]],
            ["done", "done", "failed"],
        )
        self.assertEqual(agenda.schemas.loaded_task_ids, ())
        context = next(event["text"] for event in events if event["type"] == "context")
        self.assertIn("jammed", context)


if __name__ == "__main__":
    unittest.main()
