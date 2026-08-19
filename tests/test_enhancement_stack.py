from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from intent.taxonomy import StaticTaxonomy
from routing.enhancement import EnhancementFlags, SerialTaskEnhancer
from routing.param_compiler import ParameterCompiler


def taxonomy() -> StaticTaxonomy:
    return StaticTaxonomy(
        {
            "integrity": {"declared_tool_count": 3},
            "superclasses": [{"id": "body", "label": "车身"}],
            "toolsets": [
                {"id": "window", "label": "车窗", "superclass_id": "body"},
                {"id": "door", "label": "车门", "superclass_id": "body"},
            ],
            "tools": [
                {
                    "id": "window_switch",
                    "executor_id": "window_switch",
                    "label": "车窗开关",
                    "toolset_id": "window",
                },
                {
                    "id": "window_height",
                    "executor_id": "window_height",
                    "label": "车窗高度",
                    "toolset_id": "window",
                },
                {
                    "id": "door_switch",
                    "executor_id": "door_switch",
                    "label": "车门开关",
                    "toolset_id": "door",
                },
            ],
        }
    )


class SerialEnhancementTests(unittest.TestCase):
    def test_router_correction_stays_inside_classified_toolset(self) -> None:
        enhancer = SerialTaskEnhancer(
            taxonomy(), EnhancementFlags(cmtf=True, router=True, param_compiler=True)
        )
        selected, trace = enhancer.correct_tool(
            "把车窗高度调高", "window_switch", "window"
        )
        self.assertEqual(selected, "window_height")
        self.assertNotIn("door_switch", trace[0]["candidates"])
        self.assertTrue(all(row["query_source"] == "split_task_query" for row in trace))

    def test_ambiguous_task_query_abstains(self) -> None:
        enhancer = SerialTaskEnhancer(
            taxonomy(), EnhancementFlags(cmtf=True, router=False, param_compiler=False)
        )
        selected, trace = enhancer.correct_tool("调一下车窗", "window_switch", "window")
        self.assertEqual(selected, "window_switch")
        self.assertIn("abstain", trace[0]["reason"])

    def test_split_tasks_do_not_cross_pollinate_parameters(self) -> None:
        schema = {
            "type": "object",
            "required": ["temperature"],
            "properties": {"temperature": {"type": "number", "minimum": 16, "maximum": 30}},
            "additionalProperties": False,
        }
        compiler = ParameterCompiler()
        first = compiler.compile("主驾调到22度", {}, schema)
        second = compiler.compile("副驾调到18度", {}, schema)
        self.assertEqual(first.arguments, {"temperature": 22.0})
        self.assertEqual(second.arguments, {"temperature": 18.0})

    def test_dangerous_call_requires_confirmation(self) -> None:
        schema = {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
            "x-dangerous": True,
        }
        compiler = ParameterCompiler()
        self.assertTrue(compiler.compile("删除全部数据", {}, schema).needs_clarification)
        self.assertFalse(
            compiler.compile("我确认删除全部数据", {}, schema).needs_clarification
        )


if __name__ == "__main__":
    unittest.main()
