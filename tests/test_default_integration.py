from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agenda.engine import ToolReceipt
from intent.interfaces import ClassificationPath, IntentLevel, LevelDecision
from intent.taxonomy import StaticTaxonomy
from server.defaults import IntegratedAgenda


def decision(level: IntentLevel, selected: str) -> LevelDecision:
    return LevelDecision(level, selected, 0.99, 1, 0.1)


class FakeClassifier:
    def __init__(self, taxonomy: StaticTaxonomy) -> None:
        self.taxonomy = taxonomy

    async def classify(self, query: str) -> ClassificationPath:
        tool = "ac_switch" if "空调" in query else "music_play"
        toolset = "ac" if tool == "ac_switch" else "media"
        superclass = "climate" if tool == "ac_switch" else "system"
        return ClassificationPath(
            query,
            (
                decision(IntentLevel.L0, "tool"),
                decision(IntentLevel.SUPERCLASS, superclass),
                decision(IntentLevel.TOOLSET, toolset),
                decision(IntentLevel.TOOL, tool),
            ),
        )


class FakeExecutor:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def execute(self, task, tool_id, arguments):
        self.calls.append(tool_id)
        return ToolReceipt(task.id, True, {"tool_id": tool_id, "arguments": arguments})


class DefaultIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_split_classify_schema_execute_receipt_context(self) -> None:
        document = {
            "integrity": {"declared_tool_count": 2},
            "superclasses": [
                {"id": "climate", "label": "温控"},
                {"id": "system", "label": "系统"},
            ],
            "toolsets": [
                {"id": "ac", "label": "空调", "superclass_id": "climate"},
                {"id": "media", "label": "媒体", "superclass_id": "system"},
            ],
            "tools": [
                {"id": "ac_switch", "label": "空调", "toolset_id": "ac"},
                {"id": "music_play", "label": "音乐", "toolset_id": "media"},
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "schemas").mkdir()
            (root / "schema_index.json").write_text(
                json.dumps(
                    {
                        "schemas": {
                            "ac_switch": "ac_switch.json",
                            "music_play": "music_play.json",
                        }
                    }
                ),
                encoding="utf-8",
            )
            for tool_id in ("ac_switch", "music_play"):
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
            taxonomy = StaticTaxonomy(document)
            classifier = FakeClassifier(taxonomy)
            executor = FakeExecutor()
            initial = await classifier.classify("打开空调，然后播放音乐")
            with patch("server.defaults.data_directory", return_value=root):
                agenda = IntegratedAgenda(classifier, executor)
            events = [
                event
                async for event in agenda.run("打开空调，然后播放音乐", initial)
            ]

        self.assertEqual(executor.calls, ["ac_switch", "music_play"])
        self.assertEqual(
            [event["tool_id"] for event in events if event["type"] == "tool.receipt"],
            ["ac_switch", "music_play"],
        )
        context = next(event["text"] for event in events if event["type"] == "context")
        self.assertIn("ac_switch", context)
        self.assertIn("music_play", context)


if __name__ == "__main__":
    unittest.main()
