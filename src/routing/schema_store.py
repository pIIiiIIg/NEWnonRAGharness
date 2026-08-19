"""Strict per-tool schema loading with no bulk runtime scan."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class SchemaStoreError(ValueError):
    pass


class LazySchemaStore:
    def __init__(self, data_dir: str | Path) -> None:
        root = Path(data_dir)
        with (root / "schema_index.json").open("r", encoding="utf-8") as handle:
            document = json.load(handle)
        self.integrity = document.get("integrity", {})
        self._root = root / "schemas"
        self._index: dict[str, str] = document["schemas"]
        declared = self.integrity.get("declared_tool_count")
        if declared is not None and declared != len(self._index):
            raise SchemaStoreError("declared schema count does not match index")
        if self.integrity.get("canonical_complete") and (
            len(self._index) != 546
            or not self.integrity.get("schemas_canonical")
        ):
            raise SchemaStoreError("canonical schema index must contain 546 schemas")
        self._loaded_tool_id: str | None = None
        self._loaded_schema: dict[str, Any] | None = None
        self._task_schemas: dict[str, tuple[str, dict[str, Any]]] = {}

    @property
    def loaded_tool_id(self) -> str | None:
        return self._loaded_tool_id

    def load(self, tool_id: str) -> dict[str, Any]:
        if tool_id not in self._index:
            raise SchemaStoreError(f"unknown schema: {tool_id}")
        if self._loaded_tool_id != tool_id:
            path = (self._root / self._index[tool_id]).resolve()
            if path.parent != self._root.resolve():
                raise SchemaStoreError("schema index attempted path traversal")
            with path.open("r", encoding="utf-8") as handle:
                schema = json.load(handle)
            if schema.get("tool_id") != tool_id:
                raise SchemaStoreError("schema identity mismatch")
            self._loaded_tool_id = tool_id
            self._loaded_schema = schema
        return dict(self._loaded_schema or {})

    @property
    def loaded_task_ids(self) -> tuple[str, ...]:
        return tuple(self._task_schemas)

    def load_for(self, task_id: str, tool_id: str) -> dict[str, Any]:
        """Lazily load an isolated schema slot for one concurrent task."""
        current = self._task_schemas.get(task_id)
        if current and current[0] == tool_id:
            return dict(current[1])
        if tool_id not in self._index:
            raise SchemaStoreError(f"unknown schema: {tool_id}")
        path = (self._root / self._index[tool_id]).resolve()
        if path.parent != self._root.resolve():
            raise SchemaStoreError("schema index attempted path traversal")
        with path.open("r", encoding="utf-8") as handle:
            schema = json.load(handle)
        if schema.get("tool_id") != tool_id:
            raise SchemaStoreError("schema identity mismatch")
        self._task_schemas[task_id] = (tool_id, schema)
        return dict(schema)

    def release_task(self, task_id: str) -> None:
        self._task_schemas.pop(task_id, None)

    def release(self, tool_id: str | None = None) -> None:
        if tool_id is None or self._loaded_tool_id == tool_id:
            self._loaded_tool_id = None
            self._loaded_schema = None
