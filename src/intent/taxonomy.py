"""Static taxonomy loading and constrained candidate traversal."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from .interfaces import Candidate, IntentLevel


class TaxonomyError(ValueError):
    pass


class StaticTaxonomy:
    """An immutable in-memory index loaded once at process start.

    Tool schemas are intentionally absent. Only IDs, labels and descriptions
    required for classification are retained here.
    """

    def __init__(self, document: dict[str, Any]) -> None:
        integrity = document.get("integrity", {})
        tools = document.get("tools", [])
        if integrity.get("declared_tool_count") != len(tools):
            raise TaxonomyError("declared tool count does not match tools")
        ids = [item["id"] for item in tools]
        if len(ids) != len(set(ids)):
            raise TaxonomyError("tool IDs must be unique")
        self.integrity = integrity
        self._doc = document
        self._tools = {item["id"]: item for item in tools}
        self._toolsets = {item["id"]: item for item in document.get("toolsets", [])}
        self._superclasses = {
            item["id"]: item for item in document.get("superclasses", [])
        }
        if len(self._toolsets) != len(document.get("toolsets", [])):
            raise TaxonomyError("toolset IDs must be unique")
        if len(self._superclasses) != len(document.get("superclasses", [])):
            raise TaxonomyError("superclass IDs must be unique")
        for item in self._toolsets.values():
            if item["superclass_id"] not in self._superclasses:
                raise TaxonomyError("toolset references an unknown superclass")
        for item in tools:
            if item["toolset_id"] not in self._toolsets:
                raise TaxonomyError("tool references an unknown toolset")
        if integrity.get("canonical_complete"):
            if len(tools) != 546 or not integrity.get("schemas_canonical"):
                raise TaxonomyError("canonical taxonomy must contain 546 canonical tools")
        self._by_toolset: dict[str, list[dict[str, Any]]] = {}
        for item in tools:
            self._by_toolset.setdefault(item["toolset_id"], []).append(item)
        self._by_superclass: dict[str, list[dict[str, Any]]] = {}
        for item in self._toolsets.values():
            self._by_superclass.setdefault(item["superclass_id"], []).append(item)

    @classmethod
    def from_path(
        cls, path: str | Path, migration_path: str | Path | None = None
    ) -> "StaticTaxonomy":
        source = Path(path)
        with source.open("r", encoding="utf-8") as handle:
            document = json.load(handle)
        if migration_path is None:
            candidate = source.with_name("taxonomy_migration_v2.json")
            migration_path = candidate if candidate.exists() else None
        if migration_path is not None:
            migration = json.loads(Path(migration_path).read_text(encoding="utf-8"))
            by_id = {row["id"]: row for row in document.get("toolsets", [])}
            for change in migration.get("changes", []):
                row = by_id.get(change.get("toolset_id"))
                if row is None:
                    raise TaxonomyError("migration references an unknown Toolset")
                if row.get("superclass_id") != change.get("from"):
                    raise TaxonomyError("migration source parent does not match taxonomy")
                row["superclass_id"] = change["to"]
            document.setdefault("integrity", {})["mapping_migration_version"] = (
                migration.get("format_version")
            )
        return cls(document)

    def candidates(
        self, level: IntentLevel, parent_ids: Sequence[str] = ()
    ) -> tuple[Candidate, ...]:
        if level is IntentLevel.L0:
            return (
                Candidate("conversation", "对话"),
                Candidate("tool", "工具"),
                Candidate("subagent", "子代理"),
            )
        if level is IntentLevel.SUPERCLASS:
            rows = self._superclasses.values()
        elif level is IntentLevel.TOOLSET:
            if len(parent_ids) != 1:
                raise TaxonomyError("toolset candidates require one superclass")
            rows = self._by_superclass.get(parent_ids[0], ())
        elif level is IntentLevel.TOOL:
            if len(parent_ids) != 1:
                raise TaxonomyError("tool candidates require one toolset")
            rows = self._by_toolset.get(parent_ids[0], ())
        else:
            raise TaxonomyError(f"unsupported level: {level}")
        return tuple(
            Candidate(row["id"], row.get("label", row["id"]), row.get("description", ""))
            for row in rows
        )

    def tool(self, tool_id: str) -> dict[str, Any]:
        try:
            return dict(self._tools[tool_id])
        except KeyError as exc:
            raise TaxonomyError(f"unknown tool: {tool_id}") from exc

    def toolset(self, toolset_id: str) -> dict[str, Any]:
        try:
            return dict(self._toolsets[toolset_id])
        except KeyError as exc:
            raise TaxonomyError(f"unknown toolset: {toolset_id}") from exc

    def planning_catalog(self) -> list[dict[str, str]]:
        """Return lightweight routing metadata; schemas remain unloaded."""
        return [
            {
                "category": self._toolsets[row["toolset_id"]]["superclass_id"],
                "toolset": row["toolset_id"],
                "tool": row["id"],
                "label": row.get("label", row["id"]),
                "description": row.get("description", ""),
            }
            for row in self._tools.values()
        ]
