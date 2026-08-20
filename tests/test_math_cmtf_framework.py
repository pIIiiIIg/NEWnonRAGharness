from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from intent.decision_frontier import (
    FrontierContractError,
    FrontierPolicy,
    NonRAGDecisionFrontier,
)
from intent.interfaces import ClassificationPath, IntentLevel, LevelDecision
from intent.latency_classifier import calibrate_path
from intent.taxonomy import StaticTaxonomy
from intent.taxonomy_optimizer import ConfusionPartitionOptimizer, SplitLeakageError
from routing.enhancement import EnhancementFlags, TaskEnhancer
from routing.param_compiler import ParameterCompiler
from server.classifier_factory import SerialStrategyClassifier


def taxonomy() -> StaticTaxonomy:
    return StaticTaxonomy(
        {
            "integrity": {"declared_tool_count": 4},
            "superclasses": [
                {"id": "body", "label": "车身"},
                {"id": "system", "label": "系统"},
            ],
            "toolsets": [
                {"id": "window", "label": "车窗", "superclass_id": "body"},
                {"id": "door", "label": "车门", "superclass_id": "body"},
                {"id": "account", "label": "账户", "superclass_id": "system"},
            ],
            "tools": [
                {
                    "id": "window_switch",
                    "label": "车窗开关",
                    "toolset_id": "window",
                    "resource_id": "window",
                },
                {
                    "id": "window_height",
                    "label": "车窗高度",
                    "toolset_id": "window",
                    "resource_id": "window",
                },
                {
                    "id": "door_switch",
                    "label": "车门开关",
                    "toolset_id": "door",
                    "resource_id": "door",
                },
                {
                    "id": "delete_account",
                    "label": "删除账户",
                    "toolset_id": "account",
                    "resource_id": "account",
                    "risk_level": "dangerous",
                },
            ],
        }
    )


def path() -> ClassificationPath:
    rows = (
        LevelDecision(
            IntentLevel.L0,
            "tool",
            0.99,
            3,
            1,
            {},
            (("conversation", 0.005), ("subagent", 0.005), ("tool", 0.99)),
        ),
        LevelDecision(
            IntentLevel.SUPERCLASS,
            "body",
            0.7,
            2,
            0,
            {},
            (("body", 0.7), ("system", 0.3)),
        ),
        LevelDecision(
            IntentLevel.TOOLSET,
            "window",
            0.7,
            2,
            0,
            {},
            (("door", 0.3), ("window", 0.7)),
        ),
        LevelDecision(
            IntentLevel.TOOL,
            "window_switch",
            0.52,
            2,
            0,
            {
                "tool_posteriors": {
                    "window_switch": 0.52,
                    "window_height": 0.38,
                    "door_switch": 0.08,
                    "delete_account": 0.02,
                }
            },
            (("window_height", 0.48), ("window_switch", 0.52)),
        ),
    )
    return ClassificationPath("调车窗", rows)


class MathFrameworkTests(unittest.TestCase):
    def test_frontier_never_authorizes_outside_calibrated_classes(self) -> None:
        frontier = NonRAGDecisionFrontier(
            taxonomy(), FrontierPolicy(margin=0.1, min_score=-4)
        )
        decision = frontier.decide(
            path(),
            cmtf_scores={"delete_account": 100},
            risks={
                "window_switch": 0,
                "window_height": 0,
                "door_switch": 0,
            },
        )
        self.assertEqual(
            set(decision.authorized_tool_ids), {"window_switch", "window_height", "door_switch"}
        )
        self.assertNotIn("delete_account", decision.authorized_tool_ids)
        self.assertEqual(decision.trace[0]["source"], "static_classifier_posterior")

    def test_cmtf_score_can_fix_but_cannot_inject(self) -> None:
        frontier = NonRAGDecisionFrontier(
            taxonomy(), FrontierPolicy(margin=0.1, min_score=-4)
        )
        decision = frontier.decide(
            path(),
            cmtf_scores={"window_height": 2.0, "delete_account": 100.0},
            risks={
                "window_switch": 0,
                "window_height": 0,
                "door_switch": 0,
            },
        )
        self.assertEqual(decision.selected_tool_id, "window_height")
        self.assertNotIn("delete_account", decision.authorized_tool_ids)
        height = next(row for row in decision.scores if row.tool_id == "window_height")
        self.assertAlmostEqual(
            height.score,
            height.head_log_probability + 0.7 * height.cmtf,
        )

    def test_fitted_midclass_mapping_uses_tool_posterior(self) -> None:
        frontier = NonRAGDecisionFrontier(
            taxonomy(),
            FrontierPolicy(
                margin=0.05, min_score=-5, dangerous_min_score=-5
            ),
            class_mapping={
                "window": "mid_vehicle",
                "door": "mid_vehicle",
                "account": "mid_account",
            },
        )
        decision = frontier.decide(path())
        self.assertEqual(
            set(decision.authorized_tool_ids),
            {"window_switch", "window_height", "door_switch"},
        )
        self.assertNotIn("delete_account", decision.authorized_tool_ids)

    def test_query_features_are_traced_and_candidate_only(self) -> None:
        frontier = NonRAGDecisionFrontier(
            taxonomy(),
            FrontierPolicy(margin=0.1, min_score=-5, alpha=1.0, beta=1.0),
        )
        decision = frontier.decide(path(), query="设置车窗高度")
        self.assertEqual(decision.selected_tool_id, "window_height")
        selected = next(
            row for row in decision.scores if row.tool_id == "window_height"
        )
        self.assertEqual(selected.cmtf, 1.0)
        self.assertGreater(selected.router_cue, 0.0)

    def test_dangerous_tool_has_higher_gate(self) -> None:
        risky_path = path()
        frontier = NonRAGDecisionFrontier(
            taxonomy(),
            FrontierPolicy(
                margin=0.5,
                min_score=-5,
                dangerous_min_score=-0.1,
            ),
        )
        decision = frontier.decide(risky_path, risks={"delete_account": 1})
        self.assertNotIn("delete_account", decision.authorized_tool_ids)

    def test_holdout_cannot_fit_policy_or_partition(self) -> None:
        with self.assertRaises(FrontierContractError):
            FrontierPolicy(fitted_on=("train", "holdout")).assert_holdout_safe()
        with self.assertRaises(SplitLeakageError):
            ConfusionPartitionOptimizer(taxonomy()).optimize(
                [{"split": "holdout"}], 2
            )

    def test_evidence_changes_calibrated_confidence(self) -> None:
        original = path()
        decision = original.decisions[1]
        positive = LevelDecision(
            decision.level,
            decision.candidate_id,
            decision.confidence,
            decision.candidate_count,
            decision.latency_ms,
            {"deterministic_evidence": 1.0},
            decision.posteriors,
        )
        negative = LevelDecision(
            decision.level,
            decision.candidate_id,
            decision.confidence,
            decision.candidate_count,
            decision.latency_ms,
            {"deterministic_evidence": -1.0},
            decision.posteriors,
        )
        calibration = {"superclass": {"evidence_weight": 1.0}}
        up = calibrate_path(
            ClassificationPath("q", (positive,)), calibration
        ).decisions[0].confidence
        down = calibrate_path(
            ClassificationPath("q", (negative,)), calibration
        ).decisions[0].confidence
        self.assertGreater(up, decision.confidence)
        self.assertLess(down, decision.confidence)

    def test_partition_is_reproducible_and_stable(self) -> None:
        rows = [
            {
                "split": "calibration",
                "expected_tool": "window_switch",
                "predicted_tool": "door_switch",
            }
        ]
        optimizer = ConfusionPartitionOptimizer(taxonomy())
        first = optimizer.optimize(rows, 2)
        second = optimizer.optimize(reversed(rows), 2)
        self.assertEqual(first.mapping, second.mapping)
        self.assertTrue(all(key.startswith("mid_") or key in {"window", "door", "account"}
                            for key in first.members))

    def test_no_call_and_wrong_call_remain_task_authorized(self) -> None:
        enhancer = TaskEnhancer(
            taxonomy(), EnhancementFlags(cmtf=True, router=True, param_compiler=True)
        )
        recovered, _ = enhancer.recover_missing_call(
            whole_query="调车窗高度再开门",
            evidence="调车窗高度",
            toolset_id="window",
            planner_candidates=("window_height",),
        )
        self.assertEqual(recovered, "window_height")
        corrected, trace = enhancer.correct_tool(
            whole_query="调车窗高度再开门",
            evidence="调车窗高度",
            tool_id="window_switch",
            toolset_id="window",
            planner_candidates=("window_switch", "window_height", "door_switch"),
        )
        self.assertEqual(corrected, "window_height")
        self.assertNotIn("door_switch", trace[0]["candidates"])

    def test_typed_params_use_only_task_local_evidence(self) -> None:
        schema = {
            "type": "object",
            "required": ["value"],
            "properties": {"value": {"type": "number"}},
            "additionalProperties": False,
        }
        compiler = ParameterCompiler()
        left = compiler.compile("主驾温度22度", {}, schema)
        right = compiler.compile("副驾温度18度", {}, schema)
        self.assertEqual(left.arguments, {"value": 22.0})
        self.assertEqual(right.arguments, {"value": 18.0})

    def test_typed_switch_and_position_match_canonical_schema(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "switch": {"type": "string", "enum": ["open", "close"]},
                "position": {
                    "type": "string",
                    "enum": ["driver", "secondRowRight"],
                },
            },
            "additionalProperties": False,
        }
        compiler = ParameterCompiler()
        driver = compiler.compile("关闭主驾座椅加热", {}, schema)
        rear = compiler.compile("打开二排右座椅加热", {}, schema)
        self.assertEqual(
            driver.arguments, {"switch": "close", "position": "driver"}
        )
        self.assertEqual(
            rear.arguments,
            {"switch": "open", "position": "secondRowRight"},
        )

    def test_real_taxonomy_migration_preserves_ids(self) -> None:
        source = ROOT / "data" / "tool_taxonomy.json"
        migrated = StaticTaxonomy.from_path(source)
        self.assertEqual(
            migrated.toolset("toolset_1c65040eb0")["superclass_id"], "body"
        )
        self.assertEqual(
            migrated.toolset("toolset_6be491b76b")["superclass_id"], "media"
        )
        document = json.loads(source.read_text(encoding="utf-8"))
        self.assertEqual(len(document["tools"]), 546)

    def test_serial_strategy_classifies_task_local_and_forces_order(self) -> None:
        class Fake:
            def __init__(self) -> None:
                self.calls: list[str] = []

            async def classify(self, query: str) -> ClassificationPath:
                self.calls.append(query)
                return path()

        fake = Fake()
        plan = asyncio.run(
            SerialStrategyClassifier(fake, taxonomy()).classify(
                "调高车窗，然后打开车门"
            )
        )
        self.assertEqual(fake.calls, ["调高车窗", "打开车门"])
        self.assertEqual(plan.tasks[1].depends_on, ("t1",))
        self.assertEqual(plan.source, "serial_task_local")


if __name__ == "__main__":
    unittest.main()
