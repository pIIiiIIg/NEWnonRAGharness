from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from intent.parallel_planner import ParallelIntentPlanner, PlanValidationError
from intent.taxonomy import StaticTaxonomy
from routing.enhancement import EnhancementFlags, TaskEnhancer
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


class EnhancementStackTests(unittest.TestCase):
    def test_cmtf_corrects_only_inside_planner_candidates(self) -> None:
        enhancer = TaskEnhancer(
            taxonomy(), EnhancementFlags(cmtf=True, router=False, param_compiler=False)
        )
        selected, trace = enhancer.correct_tool(
            whole_query="把车窗高度调高，然后打开车门",
            evidence="车窗高度调高",
            tool_id="window_switch",
            toolset_id="window",
            planner_candidates=("window_switch", "window_height"),
        )
        self.assertEqual(selected, "window_height")
        self.assertEqual(trace[0]["reason"], "unique_task_evidence_anchor")
        self.assertNotIn("door_switch", trace[0]["candidates"])

    def test_cmtf_no_call_recovers_or_abstains_without_injection(self) -> None:
        enhancer = TaskEnhancer(
            taxonomy(), EnhancementFlags(cmtf=True, router=True, param_compiler=True)
        )
        selected, _ = enhancer.recover_missing_call(
            whole_query="调车窗高度",
            evidence="车窗高度",
            toolset_id="window",
            planner_candidates=("window_height",),
        )
        self.assertEqual(selected, "window_height")
        selected, trace = enhancer.recover_missing_call(
            whole_query="调一下车窗",
            evidence="调一下车窗",
            toolset_id="window",
            planner_candidates=("window_switch", "window_height"),
        )
        self.assertIsNone(selected)
        self.assertIn("abstain", trace[0]["reason"])

    def test_parallel_parameter_compilation_uses_task_evidence_only(self) -> None:
        schema = {
            "type": "object",
            "required": ["temperature"],
            "properties": {"temperature": {"type": "number", "minimum": 16, "maximum": 30}},
            "additionalProperties": False,
        }
        compiler = ParameterCompiler()
        first = compiler.compile("主驾调到22度", {}, schema)
        second = compiler.compile("副驾调到18度", {}, schema)
        self.assertEqual(first.arguments["temperature"], 22.0)
        self.assertEqual(second.arguments["temperature"], 18.0)

    def test_dangerous_call_requires_explicit_confirmation(self) -> None:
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

    def test_planner_rejects_candidate_outside_task_toolset(self) -> None:
        query = "调高车窗"

        async def complete(_: str) -> str:
            return json.dumps(
                {
                    "tasks": [
                        {
                            "id": "t1",
                            "category": "body",
                            "toolset": "window",
                            "tool": "window_height",
                            "arguments": {},
                            "evidence": query,
                            "support_span": [0, len(query)],
                            "candidate_tools": ["window_height", "door_switch"],
                            "class_path": ["body", "window", "window_height"],
                            "depends_on": [],
                            "resources": [],
                        }
                    ]
                },
                ensure_ascii=False,
            )

        with self.assertRaises(PlanValidationError):
            asyncio.run(ParallelIntentPlanner(taxonomy(), complete).classify(query))


if __name__ == "__main__":
    unittest.main()
