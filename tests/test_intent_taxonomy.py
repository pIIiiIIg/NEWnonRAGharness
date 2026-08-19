from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from intent.interfaces import IntentLevel
from intent.prompt_classifier import PromptClassificationError, PromptClassifier
from intent.taxonomy import StaticTaxonomy
from tools.build_taxonomy import build


def taxonomy_document() -> dict:
    return {
        "integrity": {"declared_tool_count": 2},
        "superclasses": [{"id": "climate", "label": "温控"}],
        "toolsets": [
            {"id": "ac", "label": "空调", "superclass_id": "climate"},
        ],
        "tools": [
            {
                "id": "ac_switch",
                "label": "空调开关",
                "toolset_id": "ac",
            },
            {
                "id": "ac_temp",
                "label": "空调温度",
                "toolset_id": "ac",
            },
        ],
    }


class TaxonomyTests(unittest.TestCase):
    def test_candidates_are_hierarchically_constrained(self) -> None:
        taxonomy = StaticTaxonomy(taxonomy_document())
        self.assertEqual(
            [row.id for row in taxonomy.candidates(IntentLevel.TOOLSET, ["climate"])],
            ["ac"],
        )
        self.assertEqual(
            [row.id for row in taxonomy.candidates(IntentLevel.TOOL, ["ac"])],
            ["ac_switch", "ac_temp"],
        )

    def test_prompt_classifier_rejects_candidate_escape(self) -> None:
        taxonomy = StaticTaxonomy(taxonomy_document())

        async def run() -> None:
            classifier = PromptClassifier(
                taxonomy, lambda _: '{"id":"not_allowed","confidence":0.99}'
            )
            with self.assertRaises(PromptClassificationError):
                await classifier.classify("打开空调")

        asyncio.run(run())

    def test_prompt_classifier_records_full_path(self) -> None:
        answers = iter(
            [
                '{"id":"tool","confidence":0.99}',
                '{"id":"climate","confidence":0.98}',
                '{"id":"ac","confidence":0.97}',
                '{"id":"ac_switch","confidence":0.96}',
            ]
        )

        async def run() -> None:
            result = await PromptClassifier(
                StaticTaxonomy(taxonomy_document()), lambda _: next(answers)
            ).classify("打开空调")
            self.assertEqual(result.tool_id, "ac_switch")
            self.assertEqual([row.candidate_count for row in result.decisions], [3, 1, 1, 2])

        asyncio.run(run())

    def test_fallback_builder_marks_incomplete_and_noncanonical(self) -> None:
        source = ROOT.parent / "fullduplexharness" / "car_control_dsl.txt"
        if not source.exists():
            self.skipTest("original workspace fallback DSL unavailable")
        with tempfile.TemporaryDirectory() as directory:
            taxonomy = build(source, Path(directory), source_kind="fallback-dsl")
            self.assertEqual(taxonomy["integrity"]["declared_tool_count"], 546)
            self.assertEqual(taxonomy["integrity"]["declared_toolset_count"], 100)
            self.assertFalse(taxonomy["integrity"]["canonical_complete"])
            index = json.loads(
                (Path(directory) / "schema_index.json").read_text(encoding="utf-8")
            )
            first = next(iter(index["schemas"].values()))
            schema = json.loads(
                (Path(directory) / "schemas" / first).read_text(encoding="utf-8")
            )
            self.assertEqual(
                schema["schema_status"], "inferred_compact_dsl_not_canonical"
            )

    def test_canonical_builder_refuses_partial_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "tools.json"
            source.write_text(
                json.dumps(
                    [
                        {
                            "name": "only_one",
                            "ToolsetName": "空调",
                            "parameters": {"type": "object", "properties": {}},
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "must contain 546"):
                build(source, root / "output", source_kind="canonical")


if __name__ == "__main__":
    unittest.main()
