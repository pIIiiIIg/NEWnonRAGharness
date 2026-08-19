"""Conservative deterministic splitting of serial multi-intent utterances."""

from __future__ import annotations

import re

BOUNDARY = re.compile(
    r"(?:[；;。！!]\s*|(?:然后|接着|再|之后|随后|同时|并且|以及)\s*)"
)


def split_query(query: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", query).strip(" ，,。；;")
    if not normalized:
        return []
    parts = [part.strip(" ，,。；;") for part in BOUNDARY.split(normalized)]
    return [part for part in parts if part]
