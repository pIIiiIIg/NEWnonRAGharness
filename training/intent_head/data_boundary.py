"""Fail-closed provenance guard separating training data from CMTF evaluation."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable


KNOWN_EVAL_ONLY_SHA256 = {
    "712e7ed1b10d1dc358638e490aec06f2e0d9bb34cbe3a3ee8b77a92f9c7c9800",
    "f683c02565b852478bcddde436d3092ce64a932593225aca8438420cae1fd72a",
    "303c46d6768efe6e95188bdba19bca13f2a631cb88738fd746c28f7efb7629d3",
    "0bc68a89ffd0b5ebc7a493063f577363c4f2cc0b5f834d3142e8eea15971332e",
    "14a641da04e152d30d85f04435a293dc9f02d7ea0f319660889714f4d2cae4cd",
    "3254476029680a4748e7231881531a027eaeaaa307cbbc5a98581abd3851a1c0",
    "9183652b9654ab6fc27e0767621c1a916b161b73411f38ac95b9d3b4a7bcda39",
    "feb3dc8fb9ba99fb00db1c7df16ab119215baa91de086de751e70059cedc145a",
}
DENIED_PATH_MARKERS = (
    "/bench/evalsets/",
    "/bench/generated_audio/",
    "/cmtf-arch-h20-20260814/data/manifest.jsonl",
    "/omni-text-features-full/",
    "/omni-features-full/",
    "/omni-splits",
    "/omni-v2-splits",
    "/omni-augmentation/",
)
SPACE = re.compile(r"\s+")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _query_key(row: dict[str, Any]) -> str | None:
    query = str(row.get("query") or row.get("text") or "").strip()
    if not query:
        return None
    normalized = SPACE.sub("", query).casefold()
    return hashlib.sha256(normalized.encode()).hexdigest()


def _row_keys(rows: Iterable[dict[str, Any]]) -> tuple[set[str], set[str]]:
    ids = {
        str(row.get("sample_id") or row.get("id"))
        for row in rows
        if row.get("sample_id") is not None or row.get("id") is not None
    }
    queries = {key for row in rows if (key := _query_key(row)) is not None}
    return ids, queries


def _denied_path(value: str | Path) -> bool:
    normalized = str(value).replace("\\", "/").casefold()
    return any(marker in normalized for marker in DENIED_PATH_MARKERS)


def guard_training_inputs(
    sources: list[Path],
    approval_path: Path,
    eval_denylists: list[Path],
) -> dict[str, str]:
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    if approval.get("status") != "approved_independent_training":
        raise RuntimeError("independent training source has not been approved")
    approved = {
        str(value).lower() for value in approval.get("allowed_manifest_sha256", [])
    }
    if not approved:
        raise RuntimeError("approved training manifest hash list is empty")
    if not eval_denylists:
        raise RuntimeError("at least one eval-only denylist is required")
    denied_rows = [row for path in eval_denylists for row in _load_rows(path)]
    denied_ids, denied_queries = _row_keys(denied_rows)
    accepted: dict[str, str] = {}
    for path in sources:
        digest = sha256_file(path)
        if digest in KNOWN_EVAL_ONLY_SHA256 or _denied_path(path):
            raise RuntimeError(f"eval-only source rejected: {path}")
        if digest not in approved:
            raise RuntimeError(f"unapproved training source hash: {digest}")
        rows = _load_rows(path)
        source_ids, source_queries = _row_keys(rows)
        if source_ids & denied_ids or source_queries & denied_queries:
            raise RuntimeError("training source overlaps eval-only sample IDs or queries")
        for row in rows:
            for key in ("feature_path", "audio_path", "wav", "source_path"):
                value = row.get(key)
                if value and _denied_path(str(value)):
                    raise RuntimeError(
                        f"eval-derived {key} rejected for sample {row.get('id')}"
                    )
        accepted[str(path)] = digest
    return accepted
