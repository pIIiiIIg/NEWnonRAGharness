"""Latency-first Head/prompt classification and speculative reuse."""
from __future__ import annotations

import asyncio
import contextvars
import inspect
import json
import math
import os
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from difflib import SequenceMatcher
from typing import Any

from .interfaces import (
    Candidate,
    ClassificationPath,
    IntentLevel,
    LevelDecision,
    ParallelPlan,
    PlannedTask,
)
from .decision_frontier import NonRAGDecisionFrontier
from .taxonomy import StaticTaxonomy

Completion = Callable[[str], str | Awaitable[str]]


class FastPromptError(ValueError):
    pass


def _short_candidates(
    rows: Sequence[Candidate], prefix: str
) -> tuple[list[dict[str, str]], dict[str, str]]:
    mapping = {f"{prefix}{index}": row.id for index, row in enumerate(rows)}
    compact = [
        {"i": short, "n": row.label, "d": row.description}
        for short, row in zip(mapping, rows)
    ]
    return compact, mapping


def _parse_json_once(text: str) -> tuple[dict[str, Any], bool]:
    """Parse JSON with one deterministic, non-model repair attempt."""
    try:
        value = json.loads(text)
        if not isinstance(value, dict):
            raise TypeError
        return value, False
    except (json.JSONDecodeError, TypeError):
        repaired = text.strip()
        if repaired.startswith("```"):
            repaired = repaired.removeprefix("```json").removeprefix("```")
            repaired = repaired.removesuffix("```").strip()
        start = repaired.find("{")
        if start < 0:
            raise FastPromptError("prompt returned invalid JSON")
        try:
            value, _ = json.JSONDecoder().raw_decode(repaired[start:])
        except json.JSONDecodeError as exc:
            raise FastPromptError("prompt returned invalid JSON after repair") from exc
        if not isinstance(value, dict):
            raise FastPromptError("prompt JSON must be an object")
        return value, True


class FastTwoCallPromptClassifier:
    """Joint L0/L1 then joint Toolset/tool/arguments; never exceeds two calls."""

    def __init__(
        self,
        taxonomy: StaticTaxonomy,
        complete: Completion,
        *,
        min_confidence: float = 0.55,
    ) -> None:
        self.taxonomy = taxonomy
        self.complete = complete
        self.min_confidence = min_confidence
        self._call_count: contextvars.ContextVar[int] = contextvars.ContextVar(
            "fast_prompt_call_count", default=0
        )
        self._l0, self._l0_map = _short_candidates(
            taxonomy.candidates(IntentLevel.L0), "l"
        )
        self._super, self._super_map = _short_candidates(
            taxonomy.candidates(IntentLevel.SUPERCLASS), "c"
        )
        self._static_a = json.dumps(
            {"l0": self._l0, "classes": self._super},
            ensure_ascii=False,
            separators=(",", ":"),
        )

    async def _call(self, prompt: str) -> tuple[dict[str, Any], float, bool]:
        count = self._call_count.get()
        if count >= 2:
            raise FastPromptError("two-call budget exceeded")
        self._call_count.set(count + 1)
        started = time.perf_counter()
        outcome = self.complete(prompt)
        text = await outcome if inspect.isawaitable(outcome) else outcome
        elapsed = (time.perf_counter() - started) * 1000
        payload, repaired = _parse_json_once(str(text))
        return payload, elapsed, repaired

    async def classify(self, query: str) -> ClassificationPath:
        self._call_count.set(0)
        wall_started = time.perf_counter()
        prompt_a = (
            "受约束车载分类。禁止思维过程，只输出一个JSON对象。使用短ID。"
            '格式{"l":"l0短ID","lc":0到1,"c":"中类短ID或空","cc":0到1}。'
            "若l不是tool对应短ID，c留空。静态候选可前缀缓存。\n"
            "含打开、关闭、调节、设置、查询车辆功能等动作时必须选择tool，"
            "不要因“先/然后/请/帮我”等口语词误判为闲聊。\n"
            "明确匹配候选时lc和cc应为0.9以上；只有真正含糊时才降低置信度。\n"
            f"catalog={self._static_a}\nq={json.dumps(query, ensure_ascii=False)}"
        )
        first, elapsed_a, repaired_a = await self._call(prompt_a)
        l0_short = str(first.get("l") or "")
        if l0_short not in self._l0_map:
            raise FastPromptError("call A escaped L0 candidates")
        l0_id = self._l0_map[l0_short]
        l0_conf = float(first.get("lc", 0))
        if not 0 <= l0_conf <= 1:
            raise FastPromptError("invalid L0 confidence")
        decisions = [
            LevelDecision(
                IntentLevel.L0,
                l0_id,
                l0_conf,
                len(self._l0_map),
                elapsed_a,
                {"joint_call": "A", "json_repaired": repaired_a},
            )
        ]
        if l0_id != "tool" or l0_conf < self.min_confidence:
            low = l0_conf < self.min_confidence
            return ClassificationPath(
                query,
                tuple(decisions),
                needs_clarification=low,
                reason="low_confidence:l0" if low else None,
                source="fast_prompt",
                wall_latency_ms=(time.perf_counter() - wall_started) * 1000,
            )

        class_short = str(first.get("c") or "")
        if class_short not in self._super_map:
            raise FastPromptError("call A escaped superclass candidates")
        superclass = self._super_map[class_short]
        class_conf = float(first.get("cc", 0))
        decisions.append(
            LevelDecision(
                IntentLevel.SUPERCLASS,
                superclass,
                class_conf,
                len(self._super_map),
                elapsed_a,
                {"joint_call": "A", "json_repaired": repaired_a},
            )
        )
        if class_conf < self.min_confidence:
            return ClassificationPath(
                query,
                tuple(decisions),
                needs_clarification=True,
                reason="low_confidence:superclass",
                source="fast_prompt",
                wall_latency_ms=(time.perf_counter() - wall_started) * 1000,
            )

        toolsets = self.taxonomy.candidates(IntentLevel.TOOLSET, (superclass,))
        compact_sets, set_map = _short_candidates(toolsets, "s")
        compact_tools: list[dict[str, str]] = []
        tool_map: dict[str, str] = {}
        tool_owner: dict[str, str] = {}
        for set_index, toolset in enumerate(toolsets):
            for tool_index, tool in enumerate(
                self.taxonomy.candidates(IntentLevel.TOOL, (toolset.id,))
            ):
                short = f"t{set_index}_{tool_index}"
                tool_map[short] = tool.id
                tool_owner[short] = toolset.id
                compact_tools.append(
                    {
                        "i": short,
                        "s": f"s{set_index}",
                        "n": tool.label,
                        "d": tool.description,
                    }
                )
        catalog_b = json.dumps(
            {"sets": compact_sets, "tools": compact_tools},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        prompt_b = (
            "受约束车载细分类。禁止思维过程，只输出一个JSON对象，只能使用候选短ID。"
            '格式{"s":"Toolset短ID","sc":0到1,"t":"tool短ID",'
            '"tc":0到1,"a":{}}。a仅提取用户明确参数；不猜测。'
            "明确匹配候选时sc和tc应为0.9以上；只有真正含糊时才降低置信度。"
            "候选只属于请求A所选中类，不含schema，可前缀缓存。\n"
            f"catalog={catalog_b}\nq={json.dumps(query, ensure_ascii=False)}"
        )
        second, elapsed_b, repaired_b = await self._call(prompt_b)
        set_short = str(second.get("s") or "")
        tool_short = str(second.get("t") or "")
        if set_short not in set_map or tool_short not in tool_map:
            raise FastPromptError("call B escaped candidates")
        toolset_id = set_map[set_short]
        if tool_owner[tool_short] != toolset_id:
            raise FastPromptError("call B tool/Toolset conflict")
        set_conf = float(second.get("sc", 0))
        tool_conf = float(second.get("tc", 0))
        arguments = second.get("a", {})
        if not isinstance(arguments, dict):
            raise FastPromptError("call B arguments must be an object")
        decisions.extend(
            [
                LevelDecision(
                    IntentLevel.TOOLSET,
                    toolset_id,
                    set_conf,
                    len(set_map),
                    elapsed_b,
                    {"joint_call": "B", "json_repaired": repaired_b},
                ),
                LevelDecision(
                    IntentLevel.TOOL,
                    tool_map[tool_short],
                    tool_conf,
                    sum(1 for owner in tool_owner.values() if owner == toolset_id),
                    elapsed_b,
                    {
                        "joint_call": "B",
                        "json_repaired": repaired_b,
                        "arguments": arguments,
                    },
                ),
            ]
        )
        low = next(
            (row for row in decisions if row.confidence < self.min_confidence), None
        )
        return ClassificationPath(
            query,
            tuple(decisions),
            needs_clarification=low is not None,
            reason=f"low_confidence:{low.level.value}" if low else None,
            source="fast_prompt",
            wall_latency_ms=(time.perf_counter() - wall_started) * 1000,
        )

    @property
    def last_call_count(self) -> int:
        return self._call_count.get()


def calibrate_path(
    path: ClassificationPath,
    calibration: Mapping[str, Mapping[str, float]],
) -> ClassificationPath:
    decisions: list[LevelDecision] = []
    for decision in path.decisions:
        params = calibration.get(decision.level.value, {})
        scale = float(params.get("scale", 1.0))
        bias = float(params.get("bias", 0.0))
        evidence_weight = float(params.get("evidence_weight", 0.0))
        evidence = float(decision.raw.get("deterministic_evidence", 0.0))
        posterior = decision.posterior()
        calibrated_posterior: dict[str, float] = {}
        if posterior:
            transformed = {
                candidate: (
                    scale * math.log(max(probability, 1e-12))
                    + (bias + evidence_weight * evidence
                       if candidate == decision.candidate_id else 0.0)
                )
                for candidate, probability in posterior.items()
            }
            peak = max(transformed.values())
            denominator = sum(math.exp(value - peak) for value in transformed.values())
            calibrated_posterior = {
                candidate: math.exp(value - peak) / denominator
                for candidate, value in transformed.items()
            }
            calibrated = calibrated_posterior[decision.candidate_id]
        else:
            raw = min(max(decision.confidence, 1e-6), 1 - 1e-6)
            logit = math.log(raw / (1 - raw))
            calibrated = 1 / (
                1 + math.exp(-(scale * logit + bias + evidence_weight * evidence))
            )
        decisions.append(
            replace(
                decision,
                confidence=calibrated,
                posteriors=tuple(sorted(calibrated_posterior.items()))
                if calibrated_posterior
                else decision.posteriors,
                raw={
                    **decision.raw,
                    "raw_confidence": decision.confidence,
                    "calibrated_confidence": calibrated,
                    **(
                        {
                            "tool_posteriors": _calibrate_distribution(
                                decision.raw["tool_posteriors"],
                                decision.candidate_id,
                                scale,
                                bias + evidence_weight * evidence,
                            )
                        }
                        if isinstance(decision.raw.get("tool_posteriors"), Mapping)
                        else {}
                    ),
                },
            )
        )
    return replace(path, decisions=tuple(decisions))


def _calibrate_distribution(
    posterior: Mapping[str, Any],
    selected_id: str,
    scale: float,
    selected_bias: float,
) -> dict[str, float]:
    transformed = {
        str(candidate): scale * math.log(max(float(probability), 1e-12))
        + (selected_bias if str(candidate) == selected_id else 0.0)
        for candidate, probability in posterior.items()
    }
    peak = max(transformed.values())
    denominator = sum(math.exp(value - peak) for value in transformed.values())
    return {
        candidate: math.exp(value - peak) / denominator
        for candidate, value in transformed.items()
    }


def thresholds_from_env() -> dict[IntentLevel, float]:
    default = float(os.getenv("INTENT_HEAD_THRESHOLD", "0.80"))
    return {
        level: float(
            os.getenv(f"INTENT_HEAD_THRESHOLD_{level.value.upper()}", str(default))
        )
        for level in IntentLevel
    }


def _apply_frontier(
    path: ClassificationPath,
    frontier: NonRAGDecisionFrontier | None,
    taxonomy: StaticTaxonomy,
    query: str = "",
) -> ClassificationPath:
    if frontier is None or path.tool_id is None:
        return path
    outcome = frontier.decide(path, query=query)
    if outcome.selected_tool_id is None:
        return path
    selected_tool = taxonomy.tool(outcome.selected_tool_id)
    selected_toolset = taxonomy.toolset(str(selected_tool["toolset_id"]))
    hierarchy = {
        IntentLevel.SUPERCLASS: str(selected_toolset["superclass_id"]),
        IntentLevel.TOOLSET: str(selected_tool["toolset_id"]),
        IntentLevel.TOOL: outcome.selected_tool_id,
    }
    scores = {row.tool_id: row for row in outcome.scores}
    decisions = []
    for decision in path.decisions:
        candidate_id = hierarchy.get(decision.level, decision.candidate_id)
        confidence = decision.confidence
        level_posterior = decision.posterior()
        if candidate_id != decision.candidate_id and candidate_id in level_posterior:
            confidence = level_posterior[candidate_id]
        if (
            decision.level is IntentLevel.TOOL
            and candidate_id != decision.candidate_id
            and candidate_id in scores
        ):
            confidence = math.exp(scores[candidate_id].head_log_probability)
        raw = decision.raw
        if decision.level is IntentLevel.TOOL:
            raw = {
                **raw,
                "authorized_tool_ids": outcome.authorized_tool_ids,
                "frontier_trace": outcome.trace,
                "tool_scores": [
                    {
                        "tool_id": row.tool_id,
                        "head_log_probability": row.head_log_probability,
                        "cmtf": row.cmtf,
                        "router_cue": row.router_cue,
                        "risk": row.risk,
                        "score": row.score,
                        "authorized": row.authorized,
                    }
                    for row in outcome.scores
                ],
            }
        decisions.append(
            replace(
                decision,
                candidate_id=candidate_id,
                confidence=confidence,
                raw=raw,
            )
        )
    return replace(path, decisions=tuple(decisions))


class HybridIntentClassifier:
    """Head-first path classifier with configurable prompt fallback."""

    def __init__(
        self,
        head: Any,
        prompt: Any,
        *,
        thresholds: Mapping[IntentLevel, float] | None = None,
        calibration: Mapping[str, Mapping[str, float]] | None = None,
        frontier: NonRAGDecisionFrontier | None = None,
    ) -> None:
        self.head = head
        self.prompt = prompt
        self.taxonomy = head.taxonomy
        self.thresholds = dict(thresholds or thresholds_from_env())
        self.calibration = dict(calibration or {})
        self.frontier = frontier
        self.fallback_count = 0
        self.total_count = 0

    def _fallback_reason(self, query: str, path: ClassificationPath) -> str | None:
        if not path.decisions:
            return "head_empty"
        for decision in path.decisions:
            threshold = self.thresholds.get(decision.level, 1.0)
            if decision.confidence < threshold:
                return (
                    f"low_confidence:{decision.level.value}:"
                    f"{decision.confidence:.4f}<{threshold:.4f}"
                )
        if path.decisions[0].candidate_id == "tool":
            levels = {row.level for row in path.decisions}
            if IntentLevel.TOOL not in levels:
                return "category_conflict:incomplete_tool_path"
            if self.frontier is not None:
                frontier = self.frontier.decide(path, query=query)
                if frontier.needs_clarification:
                    return f"frontier:{frontier.reason}"
        return None

    async def classify(self, query: str) -> ClassificationPath:
        self.total_count += 1
        started = time.perf_counter()
        try:
            head_path = calibrate_path(
                await self.head.classify(query), self.calibration
            )
            head_path = _apply_frontier(
                head_path, self.frontier, self.taxonomy, query
            )
            fallback_reason = self._fallback_reason(query, head_path)
        except Exception as exc:
            fallback_reason = f"head_error:{type(exc).__name__}"
            head_path = None
        if fallback_reason is None and head_path is not None:
            return replace(
                head_path,
                source="head",
                fallback_reason=None,
                wall_latency_ms=(time.perf_counter() - started) * 1000,
            )
        self.fallback_count += 1
        prompt_path = await self.prompt.classify(query)
        return replace(
            prompt_path,
            source="prompt_fallback",
            fallback_reason=fallback_reason,
            wall_latency_ms=(time.perf_counter() - started) * 1000,
        )

    async def classify_partial(
        self, turn_id: str, query: str
    ) -> ClassificationPath:
        """Speculate with the shared head only; never spend prompt fallback."""
        method = getattr(self.head, "classify_partial", None)
        if method is None:
            return await self.head.classify(query)
        path = calibrate_path(await method(turn_id, query), self.calibration)
        return _apply_frontier(path, self.frontier, self.taxonomy, query)


class ParallelHybridClassifier:
    """Head fast path for likely-single queries, one-shot planner fallback."""

    _MULTI_HINT = re.compile(r"(然后|同时|并且|以及|再|接着|，|；|;)")

    def __init__(
        self,
        head: Any,
        planner: Any,
        *,
        thresholds: Mapping[IntentLevel, float] | None = None,
        calibration: Mapping[str, Mapping[str, float]] | None = None,
        frontier: NonRAGDecisionFrontier | None = None,
    ) -> None:
        self.head = head
        self.planner = planner
        self.taxonomy = head.taxonomy
        self.thresholds = dict(thresholds or thresholds_from_env())
        self.calibration = dict(calibration or {})
        self.frontier = frontier
        self.fallback_count = 0
        self.total_count = 0

    def _fallback_reason(self, query: str, path: ClassificationPath) -> str | None:
        if self._MULTI_HINT.search(query):
            return "multi_intent_hint"
        if not path.decisions:
            return "head_empty"
        for decision in path.decisions:
            threshold = self.thresholds.get(decision.level, 1.0)
            if decision.confidence < threshold:
                return (
                    f"low_confidence:{decision.level.value}:"
                    f"{decision.confidence:.4f}<{threshold:.4f}"
                )
        if path.decisions[0].candidate_id == "tool" and path.tool_id is None:
            return "category_conflict:incomplete_tool_path"
        if self.frontier is not None:
            frontier = self.frontier.decide(path, query=query)
            if frontier.needs_clarification:
                return f"frontier:{frontier.reason}"
        return None

    async def classify(self, query: str) -> ParallelPlan:
        self.total_count += 1
        started = time.perf_counter()
        try:
            head_path = calibrate_path(
                await self.head.classify(query), self.calibration
            )
            head_path = _apply_frontier(
                head_path, self.frontier, self.taxonomy, query
            )
            reason = self._fallback_reason(query, head_path)
        except Exception as exc:
            head_path = None
            reason = f"head_error:{type(exc).__name__}"
        if reason is not None or head_path is None:
            self.fallback_count += 1
            plan = await self.planner.classify(query)
            return replace(
                plan,
                source="parallel_prompt_fallback",
                fallback_reason=reason,
                wall_latency_ms=(time.perf_counter() - started) * 1000,
            )
        selected = {
            decision.level: decision.candidate_id
            for decision in head_path.decisions
        }
        if selected.get(IntentLevel.L0) != "tool":
            return ParallelPlan(
                query,
                (
                    PlannedTask(
                        id="t1",
                        query=query,
                        category=None,
                        toolset=None,
                        tool_id=None,
                        evidence=query,
                        support_span=(0, len(query)),
                    ),
                ),
                source="head",
                wall_latency_ms=(time.perf_counter() - started) * 1000,
            )
        toolset = str(selected[IntentLevel.TOOLSET])
        tool_id = str(selected[IntentLevel.TOOL])
        if self.frontier is not None:
            frontier = self.frontier.decide(head_path, query=query)
            candidates = frontier.authorized_tool_ids
            if frontier.selected_tool_id is not None:
                tool_id = frontier.selected_tool_id
                toolset = str(self.taxonomy.tool(tool_id)["toolset_id"])
        else:
            candidates = tuple(
                row.id
                for row in self.taxonomy.candidates(IntentLevel.TOOL, (toolset,))
            )
        return ParallelPlan(
            query,
            (
                PlannedTask(
                    id="t1",
                    query=query,
                    category=str(selected[IntentLevel.SUPERCLASS]),
                    toolset=toolset,
                    tool_id=tool_id,
                    arguments={},
                    resources=(f"toolset:{toolset}",),
                    confidence=min(row.confidence for row in head_path.decisions),
                    evidence=query,
                    support_span=(0, len(query)),
                    candidate_tool_ids=candidates,
                    class_path=(
                        str(selected[IntentLevel.SUPERCLASS]),
                        toolset,
                        tool_id,
                    ),
                ),
            ),
            source="head",
            wall_latency_ms=(time.perf_counter() - started) * 1000,
        )


class SpeculativeClassificationManager:
    """Session-local debounced partial classification with generation fencing."""

    def __init__(
        self,
        classifier: Any,
        *,
        debounce_ms: int = 120,
        min_chars: int = 4,
        ttl_ms: int = 2500,
        similarity_threshold: float = 0.92,
    ) -> None:
        self.classifier = classifier
        self.taxonomy = classifier.taxonomy
        self.debounce_ms = debounce_ms
        self.min_chars = min_chars
        self.ttl_ms = ttl_ms
        self.similarity_threshold = similarity_threshold
        self._generation = 0
        self._turn_id: str | None = None
        self._text = ""
        self._task: asyncio.Task[tuple[int, str, float, ClassificationPath]] | None = None

    async def _run(
        self, generation: int, turn_id: str, text: str
    ) -> tuple[int, str, float, ClassificationPath]:
        await asyncio.sleep(self.debounce_ms / 1000)
        classify_partial = getattr(self.classifier, "classify_partial", None)
        result = (
            await classify_partial(turn_id, text)
            if classify_partial is not None
            else await self.classifier.classify(text)
        )
        return generation, turn_id, time.perf_counter(), result

    def submit_partial(self, turn_id: str, text: str) -> None:
        normalized = text.strip()
        if len(normalized) < self.min_chars:
            return
        if turn_id != self._turn_id:
            self.cancel()
            self._turn_id = turn_id
        if normalized == self._text:
            return
        self._text = normalized
        self._generation += 1
        if self._task and not self._task.done():
            self._task.cancel()
        self._task = asyncio.create_task(
            self._run(self._generation, turn_id, normalized)
        )

    async def finalize(
        self, turn_id: str, final_text: str, eos_at: float | None = None
    ) -> ClassificationPath:
        eos_at = eos_at or time.perf_counter()
        task = self._task
        if task and task.done() and not task.cancelled():
            try:
                generation, result_turn, completed_at, result = task.result()
            except Exception:
                result = None
            else:
                age_ms = (eos_at - completed_at) * 1000
                similarity = SequenceMatcher(
                    None, self._text, final_text.strip()
                ).ratio()
                if (
                    generation == self._generation
                    and result_turn == turn_id == self._turn_id
                    and age_ms <= self.ttl_ms
                    and similarity >= self.similarity_threshold
                ):
                    return replace(
                        result,
                        query=final_text,
                        eos_visible_latency_ms=0.0,
                        speculative_reused=True,
                    )
        self._generation += 1
        if task and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        started = time.perf_counter()
        result = await self.classifier.classify(final_text)
        return replace(
            result,
            eos_visible_latency_ms=(time.perf_counter() - started) * 1000,
            speculative_reused=False,
        )

    def cancel(self) -> None:
        self._generation += 1
        if self._task and not self._task.done():
            self._task.cancel()
        self._task = None
        self._turn_id = None
        self._text = ""

    async def classify(self, query: str) -> ClassificationPath:
        return await self.classifier.classify(query)
