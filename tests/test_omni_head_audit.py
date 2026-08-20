from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from eval.audit_omni_head_predictions import audit


class OmniHeadAuditTests(unittest.TestCase):
    def test_oracle_and_hierarchical_mask_metrics(self) -> None:
        taxonomy = {
            "superclasses": [{"id": "s"}],
            "toolsets": [
                {"id": "a", "superclass_id": "s"},
                {"id": "b", "superclass_id": "s"},
            ],
            "tools": [
                {"id": "a1", "toolset_id": "a"},
                {"id": "a2", "toolset_id": "a"},
                {"id": "b1", "toolset_id": "b"},
            ],
        }
        labels = {
            "l0": ["conversation", "subagent", "tool"],
            "superclass": ["s"],
            "toolset": ["a", "b"],
            "tool": ["a1", "a2", "b1"],
        }
        manifest = {
            "id": "one",
            "l0": "tool",
            "superclass": "s",
            "toolset": "a",
            "tool": "a2",
            "modality": "audio",
        }
        prediction = {
            "expected": {level: manifest[level] for level in labels},
            "levels": {
                "l0": {"logits": {"conversation": 0, "subagent": 0, "tool": 1}},
                "superclass": {"logits": {"s": 1}},
                "toolset": {"logits": {"a": 1, "b": 0}},
                "tool": {"logits": {"a1": 1, "a2": 2, "b1": 100}},
            },
        }
        result = audit(
            {split: [prediction] for split in ("train", "calibration", "holdout")},
            {split: [manifest] for split in ("train", "calibration", "holdout")},
            taxonomy,
            {"labels": labels},
        )
        holdout = result["metrics"]["holdout"]
        self.assertEqual(holdout["global_tool_accuracy"], 0.0)
        self.assertEqual(holdout["masked_tool_accuracy"], 1.0)
        self.assertEqual(holdout["oracle_tool_given_gold_toolset"], 1.0)
        self.assertEqual(holdout["predicted_tool_in_predicted_toolset"], 1.0)
        self.assertEqual(result["train_tool_coverage"]["a2"]["audio"], 1)


if __name__ == "__main__":
    unittest.main()
