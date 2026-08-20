from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from training.independent_intent_data.generator import (
    CATALOG_SHA256,
    VERSION,
    assert_safe_path,
    generate_audio_manifest,
    generate_tool_rows,
    load_inputs,
    make_args,
    split_for,
    taxonomy_artifacts,
    validate_args,
)
from training.independent_intent_data.provenance_gate import (
    ProvenanceError,
    validate_training_input,
)
from training.independent_intent_data.teacher import build_request, prompt_hash


class IndependentIntentDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.taxonomy, cls.schemas = load_inputs(
            ROOT / "data" / "tool_taxonomy.json", ROOT / "data" / "schemas"
        )

    def test_taxonomy_covers_every_nonempty_toolset_and_tool(self) -> None:
        draft, review = taxonomy_artifacts(self.taxonomy)
        self.assertEqual(len(draft["categories"]), 30)
        self.assertEqual(len(draft["assignments"]), 96)
        self.assertEqual(review["checks"]["tools_covered"], 546)
        self.assertEqual(review["checks"]["tools_overlap"], 0)
        self.assertTrue(review["passed"])

    def test_schema_arguments_round_trip(self) -> None:
        for schema in self.schemas.values():
            for variant in range(3):
                args = make_args(schema, variant)
                validate_args(schema, json.loads(json.dumps(args, ensure_ascii=False)))

    def test_parent_split_is_stable(self) -> None:
        value = split_for("parent-1", "tool-1")
        self.assertIn(value, {"train", "calibration", "dev"})
        self.assertEqual(value, split_for("parent-1", "tool-1"))

    def test_full_pilot_has_forty_parents_per_tool(self) -> None:
        rows = generate_tool_rows(self.taxonomy, self.schemas, 40)
        self.assertEqual(len(rows), 546 * 40)
        self.assertEqual(len({row["semantic_parent_id"] for row in rows}), len(rows))
        audio = generate_audio_manifest(rows, 3)
        self.assertEqual(len(audio), 546 * 3)
        split_by_parent = {row["semantic_parent_id"]: row["split"] for row in rows}
        self.assertTrue(all(split_by_parent[row["semantic_parent_id"]] == row["split"] for row in audio))

    def test_eval_named_paths_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "forbidden"):
            assert_safe_path(ROOT / "eval" / "results" / "candidate")

    def test_teacher_request_contains_only_schema_and_seed(self) -> None:
        tool = self.taxonomy["tools"][0]
        row = generate_tool_rows(
            {**self.taxonomy, "tools": [tool]}, {tool["id"]: self.schemas[tool["id"]]}, 40
        )[0]
        request = build_request(self.schemas[tool["id"]], row, 7)
        self.assertEqual(request["seed"], 7)
        self.assertEqual(request["tool"]["tool_id"], tool["id"])
        self.assertEqual(len(prompt_hash()), 64)
        self.assertNotIn("corpus", request)

    def test_provenance_gate_rejects_missing_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ProvenanceError):
                validate_training_input(Path(directory))

    def test_constants_are_release_pinned(self) -> None:
        self.assertEqual(VERSION, "independent-intent-v0.1")
        self.assertEqual(
            CATALOG_SHA256,
            "bf7e9d9d1218c266392ca85ad07ff9708eab78af8bdaaad47d28b07c33c08214",
        )


if __name__ == "__main__":
    unittest.main()
