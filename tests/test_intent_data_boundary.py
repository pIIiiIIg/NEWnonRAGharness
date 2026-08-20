from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from training.intent_head.data_boundary import guard_training_inputs


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


class IntentDataBoundaryTest(unittest.TestCase):
    def test_unconfirmed_source_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "train.jsonl"
            deny = root / "eval.jsonl"
            write_jsonl(source, [{"id": "train-1", "query": "打开车窗"}])
            write_jsonl(deny, [{"id": "eval-1", "query": "关闭车窗"}])
            policy = root / "policy.json"
            policy.write_text(
                json.dumps(
                    {
                        "status": "awaiting_user_confirmation",
                        "allowed_manifest_sha256": [],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "has not been approved"):
                guard_training_inputs([source], policy, [deny])

    def test_eval_query_overlap_fails_even_with_different_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "train.jsonl"
            deny = root / "eval.jsonl"
            digest = write_jsonl(
                source, [{"id": "train-1", "query": " 打开  车窗 "}]
            )
            write_jsonl(deny, [{"id": "eval-9", "query": "打开车窗"}])
            policy = root / "policy.json"
            policy.write_text(
                json.dumps(
                    {
                        "status": "approved_independent_training",
                        "allowed_manifest_sha256": [digest],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "overlaps eval-only"):
                guard_training_inputs([source], policy, [deny])

    def test_approved_independent_source_passes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "train.jsonl"
            deny = root / "eval.jsonl"
            digest = write_jsonl(
                source, [{"id": "train-1", "query": "打开独立设备"}]
            )
            write_jsonl(deny, [{"id": "eval-1", "query": "关闭车窗"}])
            policy = root / "policy.json"
            policy.write_text(
                json.dumps(
                    {
                        "status": "approved_independent_training",
                        "allowed_manifest_sha256": [digest],
                    }
                ),
                encoding="utf-8",
            )
            accepted = guard_training_inputs([source], policy, [deny])
            self.assertEqual(accepted[str(source)], digest)


if __name__ == "__main__":
    unittest.main()
