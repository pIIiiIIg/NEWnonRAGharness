"""Six-segment context assembly with ephemeral current-task schema."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class ContextSegments:
    system_prompt: str
    conversation_history: tuple[dict[str, str], ...]
    current_input: str
    task_plan: tuple[dict[str, Any], ...]
    external_feedback: tuple[dict[str, Any], ...]
    current_task_prompt: dict[str, Any]

    def to_prompt(self) -> str:
        sections = (
            ("SYSTEM", self.system_prompt),
            ("HISTORY", self.conversation_history),
            ("CURRENT_INPUT", self.current_input),
            ("TASK_PLAN", self.task_plan),
            ("EXTERNAL_FEEDBACK", self.external_feedback),
            ("CURRENT_TASK", self.current_task_prompt),
        )
        return "\n".join(
            f"<{name}>\n"
            + (
                value
                if isinstance(value, str)
                else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            )
            + f"\n</{name}>"
            for name, value in sections
        )


class ContextAssembler:
    def assemble(
        self,
        *,
        system_prompt: str,
        conversation_history: Sequence[dict[str, str]],
        current_input: str,
        task_plan: Sequence[dict[str, Any]],
        external_feedback: Sequence[dict[str, Any]],
        current_task_id: str = "",
        current_task_query: str = "",
        tool_id: str | None = None,
        tool_schema: dict[str, Any] | None = None,
    ) -> ContextSegments:
        if (tool_id is None) != (tool_schema is None):
            raise ValueError("tool ID and schema must be supplied together")
        current: dict[str, Any] = {}
        if current_task_id:
            current["task_id"] = current_task_id
        if current_task_query:
            current["query"] = current_task_query
        if tool_id is not None:
            current["tool_id"] = tool_id
            current["tool_schema"] = tool_schema
        return ContextSegments(
            system_prompt=system_prompt,
            conversation_history=tuple(conversation_history),
            current_input=current_input,
            task_plan=tuple(task_plan),
            external_feedback=tuple(external_feedback),
            current_task_prompt=current,
        )
