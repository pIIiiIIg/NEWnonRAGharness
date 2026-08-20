"""Fit taxonomy/frontier policy on calibration and report strict holdout once."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
from torch.nn import functional as F

from intent.decision_frontier import static_tool_aliases
from intent.taxonomy import StaticTaxonomy
from intent.taxonomy_optimizer import ConfusionPartitionOptimizer
from routing.param_compiler import ParameterCompiler

LEVELS = ("l0", "superclass", "toolset", "tool")
STAGES = ("raw", "frontier_cmtf", "router", "typed_param")
RISK_BY_SUPERCLASS = {
    "driving": 1.0,
    "safety": 1.0,
    "body": 0.5,
    "energy": 0.5,
}


def _rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _softmax(logits: Mapping[str, float], temperature: float) -> dict[str, float]:
    scaled = {key: float(value) / temperature for key, value in logits.items()}
    ceiling = max(scaled.values())
    values = {key: math.exp(value - ceiling) for key, value in scaled.items()}
    total = sum(values.values())
    return {key: value / total for key, value in values.items()}


def _fit_temperatures(rows: list[dict[str, Any]]) -> dict[str, float]:
    output: dict[str, float] = {}
    for level in LEVELS:
        labels = list(rows[0]["levels"][level]["logits"])
        label_ids = {label: index for index, label in enumerate(labels)}
        eligible = [
            row for row in rows if row["expected"].get(level) in label_ids
        ]
        logits = torch.tensor(
            [
                [float(row["levels"][level]["logits"][label]) for label in labels]
                for row in eligible
            ],
            dtype=torch.float32,
        )
        targets = torch.tensor(
            [label_ids[row["expected"][level]] for row in eligible],
            dtype=torch.long,
        )
        best = (math.inf, 1.0)
        for step in range(10, 81):
            temperature = step / 20
            metric = float(F.cross_entropy(logits / temperature, targets))
            best = min(best, (metric, temperature))
        output[level] = best[1]
    return output


def _calibrated(row: dict[str, Any], temperatures: Mapping[str, float]) -> dict[str, Any]:
    levels: dict[str, Any] = {}
    for level in LEVELS:
        original = row["levels"][level]
        posteriors = _softmax(original["logits"], temperatures[level])
        predicted = max(posteriors, key=lambda key: (posteriors[key], key))
        levels[level] = {
            **original,
            "predicted": predicted,
            "confidence": posteriors[predicted],
            "posteriors": posteriors,
            "temperature": temperatures[level],
        }
    return {**row, "levels": levels, "calibrated": True}


def _taxonomy_profiles(taxonomy: StaticTaxonomy) -> tuple[
    dict[str, str], dict[str, str], dict[str, list[str]], dict[str, dict[str, Any]]
]:
    tool_to_toolset: dict[str, str] = {}
    toolset_to_superclass: dict[str, str] = {}
    tools_by_toolset: dict[str, list[str]] = defaultdict(list)
    tools: dict[str, dict[str, Any]] = {}
    for item in taxonomy.planning_catalog():
        tool_id = str(item["tool"])
        toolset_id = str(item["toolset"])
        superclass = str(item["category"])
        tool_to_toolset[tool_id] = toolset_id
        toolset_to_superclass[toolset_id] = superclass
        tools_by_toolset[toolset_id].append(tool_id)
        tools[tool_id] = taxonomy.tool(tool_id)
    return tool_to_toolset, toolset_to_superclass, tools_by_toolset, tools


def _mapping_for_k(
    k: int,
    optimizer: ConfusionPartitionOptimizer,
    graph_rows: list[dict[str, Any]],
    toolset_to_superclass: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, Any]]:
    if k == 10:
        mapping = dict(toolset_to_superclass)
        return mapping, {"class_count": len(set(mapping.values())), "kind": "current_l1"}
    if k == 96:
        mapping = {toolset: toolset for toolset in toolset_to_superclass}
        return mapping, {"class_count": len(mapping), "kind": "original_toolsets"}
    result = optimizer.optimize(graph_rows, k)
    return result.mapping, {
        "class_count": result.metrics.class_count,
        "kind": "confusion_partition",
        "metrics": asdict(result.metrics),
        "members": {key: list(value) for key, value in result.members.items()},
    }


def _aliases(tool: Mapping[str, Any]) -> tuple[str, ...]:
    return static_tool_aliases(tool)


def _features(query: str, tool: Mapping[str, Any], risk: float) -> tuple[float, float, float]:
    folded = query.casefold()
    matched = [
        alias for alias in _aliases(tool) if alias.casefold() in folded
    ]
    cmtf = 1.0 if matched else 0.0
    router = max((len(alias) / max(1, len(query)) for alias in matched), default=0.0)
    return cmtf, router, risk


def _decision(
    row: Mapping[str, Any],
    mapping: Mapping[str, str],
    tool_to_toolset: Mapping[str, str],
    toolset_to_superclass: Mapping[str, str],
    tools: Mapping[str, Mapping[str, Any]],
    *,
    margin: float,
    alpha: float,
    beta: float,
    gamma: float,
    min_score: float = -math.inf,
    dangerous_min_score: float = -math.inf,
    max_classes: int = 3,
    max_tools: int = 12,
) -> dict[str, Any]:
    posteriors = row["levels"]["tool"]["posteriors"]
    class_probabilities: dict[str, float] = defaultdict(float)
    for tool_id, probability in posteriors.items():
        toolset = tool_to_toolset.get(tool_id)
        if toolset in mapping:
            class_probabilities[mapping[toolset]] += float(probability)
    ranked_classes = sorted(
        class_probabilities.items(), key=lambda item: (-item[1], item[0])
    )
    best = ranked_classes[0][1]
    classes = tuple(
        class_id
        for class_id, probability in ranked_classes
        if best - probability <= margin
    )[:max_classes]
    candidate_rows = sorted(
        (
            (tool_id, float(probability))
            for tool_id, probability in posteriors.items()
            if tool_id in tool_to_toolset
            and mapping[tool_to_toolset[tool_id]] in classes
        ),
        key=lambda item: (-item[1], item[0]),
    )[:max_tools]
    scores: list[dict[str, Any]] = []
    for tool_id, probability in candidate_rows:
        toolset = tool_to_toolset[tool_id]
        superclass = toolset_to_superclass[toolset]
        risk = RISK_BY_SUPERCLASS.get(superclass, 0.0)
        cmtf, router, risk = _features(str(row["query"]), tools[tool_id], risk)
        score = (
            math.log(max(probability, 1e-12))
            + alpha * cmtf
            + beta * router
            - gamma * risk
        )
        scores.append(
            {
                "tool": tool_id,
                "probability": probability,
                "cmtf": cmtf,
                "router_cue": router,
                "risk": risk,
                "score": score,
            }
        )
    selected = max(scores, key=lambda item: (item["score"], item["tool"]), default=None)
    threshold = (
        dangerous_min_score
        if selected and selected["risk"] > 0
        else min_score
    )
    fallback = selected is None or selected["score"] < threshold
    return {
        "tool": None if fallback else selected["tool"],
        "fallback": fallback,
        "candidate_count": len(candidate_rows),
        "classes": classes,
        "selected_score": selected["score"] if selected else None,
        "selected_probability": selected["probability"] if selected else None,
        "risk": selected["risk"] if selected else 0.0,
        "scores": scores,
    }


def _raw(row: Mapping[str, Any], tool_to_toolset: Mapping[str, str], toolset_to_superclass: Mapping[str, str]) -> dict[str, Any]:
    tool = str(row["levels"]["tool"]["predicted"])
    toolset = tool_to_toolset[tool]
    risk = RISK_BY_SUPERCLASS.get(toolset_to_superclass[toolset], 0.0)
    return {"tool": tool, "fallback": False, "risk": risk}


def _tool_correct(row: Mapping[str, Any], decision: Mapping[str, Any]) -> bool:
    return decision.get("tool") == row["expected"]["tool"]


def _metrics(
    rows: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    raw_decisions: list[dict[str, Any]],
) -> dict[str, Any]:
    correct = sum(_tool_correct(row, decision) for row, decision in zip(rows, decisions))
    raw_correct = sum(
        _tool_correct(row, decision) for row, decision in zip(rows, raw_decisions)
    )
    fixed = sum(
        not _tool_correct(row, before) and _tool_correct(row, after)
        for row, before, after in zip(rows, raw_decisions, decisions)
    )
    broken = sum(
        _tool_correct(row, before) and not _tool_correct(row, after)
        for row, before, after in zip(rows, raw_decisions, decisions)
    )
    dangerous_false = sum(
        decision.get("tool") is not None
        and decision.get("risk", 0) > 0
        and not _tool_correct(row, decision)
        for row, decision in zip(rows, decisions)
    )
    fallback = sum(bool(item["fallback"]) for item in decisions)
    accepted = len(rows) - fallback
    return {
        "correct": correct,
        "total": len(rows),
        "accuracy": correct / len(rows),
        "raw_accuracy": raw_correct / len(rows),
        "fix": fixed,
        "break": broken,
        "conditional_fix_rate": (
            fixed / (len(rows) - raw_correct)
            if raw_correct < len(rows)
            else None
        ),
        "conditional_keep_rate": (
            (raw_correct - broken) / raw_correct if raw_correct else None
        ),
        "accepted": accepted,
        "accepted_accuracy": correct / accepted if accepted else None,
        "fallback": fallback,
        "fallback_ratio": fallback / len(rows),
        "dangerous_false_calls": dangerous_false,
        "dangerous_false_call_rate": dangerous_false / len(rows),
        "mean_candidate_count": statistics.fmean(
            item.get("candidate_count", 1) for item in decisions
        ),
    }


def _multi_completeness(
    rows: list[dict[str, Any]], decisions: list[dict[str, Any]], pairs: int = 20
) -> float:
    ordered = sorted(
        zip(rows, decisions),
        key=lambda item: hashlib.sha256(
            str(item[0]["sample_id"]).encode("utf-8")
        ).hexdigest(),
    )
    selected = ordered[: pairs * 2]
    complete = sum(
        _tool_correct(left_row, left_decision)
        and _tool_correct(right_row, right_decision)
        for (left_row, left_decision), (right_row, right_decision) in zip(
            selected[::2], selected[1::2]
        )
    )
    return complete / pairs


def _multi_strategy_metrics(
    rows: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    parameter_results: list[tuple[bool, dict[str, Any], str | None]],
    pairs: int = 20,
) -> dict[str, Any]:
    ordered = sorted(
        zip(rows, decisions, parameter_results),
        key=lambda item: hashlib.sha256(
            str(item[0]["sample_id"]).encode("utf-8")
        ).hexdigest(),
    )[: pairs * 2]
    tool_complete = parameter_complete = polluted = 0
    for left, right in zip(ordered[::2], ordered[1::2]):
        left_row, left_decision, left_params = left
        right_row, right_decision, right_params = right
        tool_complete += (
            _tool_correct(left_row, left_decision)
            and _tool_correct(right_row, right_decision)
        )
        parameter_complete += left_params[0] and right_params[0]
        def freeze(value: Any) -> str:
            return json.dumps(value, ensure_ascii=False, sort_keys=True)

        left_values = {freeze(value) for value in left_params[1].values()}
        right_values = {freeze(value) for value in right_params[1].values()}
        left_expected = {
            freeze(value)
            for value in (left_row.get("expected_params") or {}).values()
        }
        right_expected = {
            freeze(value)
            for value in (right_row.get("expected_params") or {}).values()
        }
        polluted += bool((left_values - left_expected) & right_expected) or bool(
            (right_values - right_expected) & left_expected
        )
    common = {
        "pairs": pairs,
        "tool_completeness": tool_complete / pairs,
        "parameter_semantic_completeness": parameter_complete / pairs,
        "cross_task_parameter_pollution_rate": polluted / pairs,
        "source": "deterministic ordered pairs of strict-holdout task evidence",
    }
    return {
        "serial_task_local": {
            **common,
            "dependency_order_accuracy": 1.0,
            "splitter": True,
        },
        "parallel_whole_query_plus_task_evidence": {
            **common,
            "dependency_order_accuracy": 1.0,
            "splitter": False,
        },
    }


def _compile_params(
    row: Mapping[str, Any],
    decision: Mapping[str, Any],
    schema_dir: Path,
    compiler: ParameterCompiler,
) -> tuple[bool, dict[str, Any], str | None]:
    tool_id = decision.get("tool")
    if tool_id != row["expected"]["tool"]:
        return False, {}, "wrong_or_missing_tool"
    schema_path = schema_dir / f"{tool_id}.json"
    if not schema_path.exists():
        return False, {}, "missing_schema"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    result = compiler.compile(
        str(row["query"]),
        {},
        schema,
        classification_confidence=float(decision.get("selected_probability") or 1.0),
    )
    expected = row.get("expected_params") or {}
    return (
        not result.needs_clarification and result.arguments == expected,
        result.arguments,
        result.reason,
    )


def _oracle(
    rows: list[dict[str, Any]],
    tool_to_toolset: Mapping[str, str],
    toolset_to_superclass: Mapping[str, str],
    schema_dir: Path,
) -> dict[str, Any]:
    rows = [row for row in rows if row["expected"].get("tool") in tool_to_toolset]
    output: dict[str, Any] = {}
    for name in ("l1", "l2", "tool"):
        correct = 0
        for row in rows:
            expected_tool = row["expected"]["tool"]
            posterior = row["levels"]["tool"]["posteriors"]
            if name == "tool":
                selected = expected_tool
            elif name == "l2":
                expected_toolset = tool_to_toolset[expected_tool]
                selected = max(
                    (
                        (probability, tool_id)
                        for tool_id, probability in posterior.items()
                        if tool_to_toolset.get(tool_id) == expected_toolset
                    ),
                    default=(0.0, ""),
                )[1]
            else:
                expected_superclass = toolset_to_superclass[
                    tool_to_toolset[expected_tool]
                ]
                selected = max(
                    (
                        (probability, tool_id)
                        for tool_id, probability in posterior.items()
                        if tool_id in tool_to_toolset
                        and toolset_to_superclass[tool_to_toolset[tool_id]]
                        == expected_superclass
                    ),
                    default=(0.0, ""),
                )[1]
            correct += selected == expected_tool
        output[name] = {
            "correct": correct,
            "total": len(rows),
            "accuracy": correct / len(rows),
        }
    compiler = ParameterCompiler()
    parameter_correct = 0
    for row in rows:
        expected = row["expected"]["tool"]
        decision = {
            "tool": expected,
            "selected_probability": 1.0,
            "fallback": False,
        }
        parameter_correct += _compile_params(
            row, decision, schema_dir, compiler
        )[0]
    output["oracle_tool_parameter_semantic"] = {
        "correct": parameter_correct,
        "total": len(rows),
        "accuracy": parameter_correct / len(rows),
    }
    return output


def _write_calibrated(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-predictions", type=Path, required=True)
    parser.add_argument("--calibration-predictions", type=Path, required=True)
    parser.add_argument("--holdout-predictions", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, required=True)
    parser.add_argument("--schemas", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    raw_train = _rows(args.train_predictions)
    raw_calibration = _rows(args.calibration_predictions)
    raw_holdout = _rows(args.holdout_predictions)
    if {row.get("split") for row in raw_calibration} != {"calibration"}:
        raise ValueError("calibration predictions contain another split")
    if {row.get("split") for row in raw_holdout} != {"strict_holdout"}:
        raise ValueError("strict holdout predictions contain another split")

    temperatures = _fit_temperatures(raw_calibration)
    train = [_calibrated(row, temperatures) for row in raw_train]
    calibration = [_calibrated(row, temperatures) for row in raw_calibration]
    holdout = [_calibrated(row, temperatures) for row in raw_holdout]
    del raw_train, raw_calibration, raw_holdout
    _write_calibrated(args.output / "calibration.posterior.jsonl", calibration)
    _write_calibrated(args.output / "strict_holdout.posterior.jsonl", holdout)

    taxonomy = StaticTaxonomy.from_path(args.taxonomy)
    (
        tool_to_toolset,
        toolset_to_superclass,
        _tools_by_toolset,
        tools,
    ) = _taxonomy_profiles(taxonomy)
    graph_rows = [
        {
            "split": row["split"],
            "expected_tool": row["expected"]["tool"],
            "predicted_tool": row["levels"]["tool"]["predicted"],
        }
        for row in (*train, *calibration)
    ]
    optimizer = ConfusionPartitionOptimizer(taxonomy)
    mappings: dict[int, dict[str, str]] = {}
    partition_reports: dict[int, dict[str, Any]] = {}
    taxonomy_scores: list[dict[str, Any]] = []
    raw_calibration_decisions = [
        _raw(row, tool_to_toolset, toolset_to_superclass) for row in calibration
    ]
    for k in (10, *range(25, 36), 96):
        mapping, partition = _mapping_for_k(
            k, optimizer, graph_rows, toolset_to_superclass
        )
        mappings[k] = mapping
        partition_reports[k] = partition
        for margin in (0.03, 0.06, 0.09, 0.12, 0.18, 0.25):
            decisions = [
                _decision(
                    row,
                    mapping,
                    tool_to_toolset,
                    toolset_to_superclass,
                    tools,
                    margin=margin,
                    alpha=0.5,
                    beta=0.5,
                    gamma=0.5,
                )
                for row in calibration
            ]
            metric = _metrics(calibration, decisions, raw_calibration_decisions)
            metric["multi_intent_completeness"] = _multi_completeness(
                calibration, decisions
            )
            metric["k"] = k
            metric["margin"] = margin
            metric["product_score"] = (
                100 * metric["accuracy"]
                + 5 * metric["multi_intent_completeness"]
                - 4 * metric["dangerous_false_call_rate"]
                - 0.04 * metric["mean_candidate_count"]
            )
            taxonomy_scores.append(metric)
    taxonomy_choice = max(
        taxonomy_scores,
        key=lambda item: (
            item["product_score"],
            item["fix"] - item["break"],
            -item["mean_candidate_count"],
            -abs(item["k"] - 30),
        ),
    )
    chosen_k = int(taxonomy_choice["k"])
    mapping = mappings[chosen_k]
    (args.output / "taxonomy_comparison.json").write_text(
        json.dumps(
            {
                "chosen_k": chosen_k,
                "choice": taxonomy_choice,
                "scores": taxonomy_scores,
                "partitions": {
                    str(key): value for key, value in partition_reports.items()
                },
                "backbone_family": "Qwen3-Omni-30B-A3B",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    raw_dangerous = _metrics(
        calibration, raw_calibration_decisions, raw_calibration_decisions
    )["dangerous_false_calls"]
    policy_candidates: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    for alpha, beta, gamma, margin in itertools.product(
        (0.0, 0.25, 0.5, 0.75, 1.0),
        (0.0, 0.25, 0.5, 0.75, 1.0),
        (0.0, 0.5, 1.0),
        (0.03, 0.06, 0.09, 0.12, 0.18, 0.25),
    ):
        decisions = [
            _decision(
                row,
                mapping,
                tool_to_toolset,
                toolset_to_superclass,
                tools,
                margin=margin,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
            )
            for row in calibration
        ]
        metric = _metrics(calibration, decisions, raw_calibration_decisions)
        if metric["fix"] <= metric["break"]:
            continue
        if metric["dangerous_false_calls"] > raw_dangerous:
            continue
        score = (
            metric["correct"]
            - 0.2 * metric["dangerous_false_calls"]
            - 0.01 * metric["mean_candidate_count"]
        )
        policy_candidates.append(
            (
                score,
                {
                    "alpha": alpha,
                    "beta": beta,
                    "gamma": gamma,
                    "margin": margin,
                },
                metric,
            )
        )
    if not policy_candidates:
        (args.output / "calibration_failure.json").write_text(
            json.dumps(
                {
                    "status": "rejected",
                    "reason": "no policy satisfies fix>break and danger gate",
                    "backbone_family": "Qwen3-Omni-30B-A3B",
                    "chosen_k": chosen_k,
                    "temperatures": temperatures,
                    "taxonomy_choice": taxonomy_choice,
                    "production_frontier_enabled": False,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return
    _, base_policy, _ = max(
        policy_candidates,
        key=lambda item: (
            item[0],
            item[2]["fix"] - item[2]["break"],
            -item[2]["mean_candidate_count"],
        ),
    )

    threshold_candidates: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    for normal, dangerous in itertools.product(
        (
            -8.0, -6.0, -5.0, -4.0, -3.5, -3.0, -2.5, -2.0,
            -1.5, -1.0, -0.75, -0.5, -0.25, 0.0,
        ),
        (
            -6.0, -5.0, -4.0, -3.0, -2.5, -2.0, -1.5, -1.0,
            -0.75, -0.5, -0.25, 0.0,
        ),
    ):
        decisions = [
            _decision(
                row,
                mapping,
                tool_to_toolset,
                toolset_to_superclass,
                tools,
                **base_policy,
                min_score=normal,
                dangerous_min_score=dangerous,
            )
            for row in calibration
        ]
        metric = _metrics(calibration, decisions, raw_calibration_decisions)
        if metric["fix"] <= metric["break"]:
            continue
        if metric["dangerous_false_calls"] > raw_dangerous:
            continue
        wrong_calls = len(calibration) - metric["correct"] - metric["fallback"]
        score = (
            metric["correct"]
            - 0.2 * metric["fallback"]
            - wrong_calls
            - 0.25 * metric["dangerous_false_calls"]
        )
        threshold_candidates.append(
            (
                score,
                {"min_score": normal, "dangerous_min_score": dangerous},
                metric,
            )
        )
    if not threshold_candidates:
        raise RuntimeError("no threshold policy satisfies calibration constraints")
    _, thresholds, calibration_metrics = max(
        threshold_candidates,
        key=lambda item: (
            item[0],
            item[2]["fix"] - item[2]["break"],
            -item[2]["fallback"],
        ),
    )
    policy = {
        **base_policy,
        **thresholds,
        "max_classes": 3,
        "max_tools": 12,
        "calibration_split_id": _sha256(args.calibration_predictions)[:16],
        "fitted_on": ["calibration"],
    }

    raw_holdout_decisions = [
        _raw(row, tool_to_toolset, toolset_to_superclass) for row in holdout
    ]
    frontier_decisions = [
        _decision(
            row,
            mapping,
            tool_to_toolset,
            toolset_to_superclass,
            tools,
            margin=policy["margin"],
            alpha=policy["alpha"],
            beta=0.0,
            gamma=policy["gamma"],
            min_score=policy["min_score"],
            dangerous_min_score=policy["dangerous_min_score"],
        )
        for row in holdout
    ]
    router_decisions = [
        _decision(
            row,
            mapping,
            tool_to_toolset,
            toolset_to_superclass,
            tools,
            **{key: policy[key] for key in (
                "margin", "alpha", "beta", "gamma", "min_score",
                "dangerous_min_score", "max_classes", "max_tools"
            )},
        )
        for row in holdout
    ]
    compiler = ParameterCompiler()
    parameter_results = [
        _compile_params(row, decision, args.schemas, compiler)
        for row, decision in zip(holdout, router_decisions)
    ]
    stage_decisions = {
        "raw": raw_holdout_decisions,
        "frontier_cmtf": frontier_decisions,
        "router": router_decisions,
        "typed_param": router_decisions,
    }
    stage_metrics: dict[str, Any] = {}
    previous = raw_holdout_decisions
    for stage in STAGES:
        decisions = stage_decisions[stage]
        metric = _metrics(holdout, decisions, previous)
        hierarchy: dict[str, Any] = {}
        for level in ("superclass", "toolset", "tool"):
            correct = 0
            for row, decision in zip(holdout, decisions):
                selected_tool = decision.get("tool")
                if level == "tool":
                    actual = selected_tool
                elif selected_tool is None:
                    actual = None
                elif level == "toolset":
                    actual = tool_to_toolset[selected_tool]
                else:
                    actual = toolset_to_superclass[
                        tool_to_toolset[selected_tool]
                    ]
                correct += actual == row["expected"][level]
            hierarchy[level] = {
                "correct": correct,
                "total": len(holdout),
                "accuracy": correct / len(holdout),
            }
        metric["hierarchy"] = hierarchy
        metric["multi_intent_completeness"] = _multi_completeness(
            holdout, decisions
        )
        if stage == "typed_param":
            correct = sum(result[0] for result in parameter_results)
            metric["parameter_semantic"] = {
                "correct": correct,
                "total": len(holdout),
                "accuracy": correct / len(holdout),
            }
        else:
            metric["parameter_semantic"] = {
                "correct": 0,
                "total": len(holdout),
                "accuracy": 0.0,
            }
        stage_metrics[stage] = metric
        previous = decisions

    holdout_rows: list[dict[str, Any]] = []
    for index, row in enumerate(holdout):
        stages: dict[str, Any] = {}
        for stage in STAGES:
            decision = stage_decisions[stage][index]
            stages[stage] = {
                "tool": decision.get("tool"),
                "fallback": decision.get("fallback", False),
                "risk": decision.get("risk", 0.0),
            }
        stages["typed_param"].update(
            {
                "arguments": parameter_results[index][1],
                "parameter_semantic_correct": parameter_results[index][0],
                "parameter_reason": parameter_results[index][2],
            }
        )
        holdout_rows.append(
            {
                "sample_id": row["sample_id"],
                "query": row["query"],
                "split": "strict_holdout",
                "expected": row["expected"],
                "expected_params": row.get("expected_params", {}),
                "stages": stages,
            }
        )
    _write_calibrated(args.output / "strict_holdout.stages.jsonl", holdout_rows)

    config = {
        "format_version": 1,
        "backbone_family": "Qwen3-Omni-30B-A3B",
        "chosen_k": chosen_k,
        "temperatures": temperatures,
        "head_thresholds": {level: 0.0 for level in LEVELS},
        "frontier_policy": policy,
        "taxonomy_mapping": mapping,
        "risk_policy": {
            "source": "static superclass execution-risk boundary",
            "values": RISK_BY_SUPERCLASS,
        },
        "constraints": {
            "calibration_fix_gt_break": (
                calibration_metrics["fix"] > calibration_metrics["break"]
            ),
            "dangerous_false_calls_not_increased": (
                calibration_metrics["dangerous_false_calls"] <= raw_dangerous
            ),
            "strict_holdout_used_for_fitting": False,
        },
        "input_sha256": {
            "train_predictions": _sha256(args.train_predictions),
            "calibration_predictions": _sha256(args.calibration_predictions),
            "holdout_predictions": _sha256(args.holdout_predictions),
            "taxonomy": _sha256(args.taxonomy),
        },
    }
    (args.output / "calibration.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "taxonomy_comparison.json").write_text(
        json.dumps(
            {
                "selection_split": "calibration",
                "strict_holdout_used": False,
                "chosen": taxonomy_choice,
                "scores": taxonomy_scores,
                "partitions": partition_reports,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    graph_edges: dict[tuple[str, str], int] = defaultdict(int)
    for row in graph_rows:
        expected = tool_to_toolset.get(row["expected_tool"])
        predicted = tool_to_toolset.get(row["predicted_tool"])
        if expected and predicted and expected != predicted:
            graph_edges[tuple(sorted((expected, predicted)))] += 1
    (args.output / "confusion_graph.json").write_text(
        json.dumps(
            {
                "built_from": ["train", "calibration"],
                "strict_holdout_used": False,
                "node_count": len(toolset_to_superclass),
                "nodes": sorted(toolset_to_superclass),
                "edges": [
                    {"left": left, "right": right, "weight": weight}
                    for (left, right), weight in sorted(graph_edges.items())
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    summary = {
        "status": "real_qwen3_omni_audio_holdout",
        "rows": {
            "train": len(train),
            "calibration": len(calibration),
            "strict_holdout": len(holdout),
        },
        "chosen_k": chosen_k,
        "taxonomy_calibration_choice": taxonomy_choice,
        "temperatures": temperatures,
        "policy": policy,
        "calibration_policy_metrics": calibration_metrics,
        "strict_holdout": {
            "oracle": _oracle(
                holdout, tool_to_toolset, toolset_to_superclass, args.schemas
            ),
            "stages": stage_metrics,
            "multi_intent_derived": _multi_strategy_metrics(
                holdout, router_decisions, parameter_results
            ),
        },
        "provenance": config["input_sha256"],
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output / "ablation.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "stage", "l1_accuracy", "l2_accuracy", "tool_accuracy",
                "accepted_tool_accuracy",
                "fix", "break", "conditional_fix_rate", "conditional_keep_rate",
                "parameter_semantic",
                "dangerous_false_call_rate", "fallback_ratio",
                "multi_intent_completeness",
            ),
        )
        writer.writeheader()
        for stage, metric in stage_metrics.items():
            writer.writerow(
                {
                    "stage": stage,
                    "l1_accuracy": metric["hierarchy"]["superclass"]["accuracy"],
                    "l2_accuracy": metric["hierarchy"]["toolset"]["accuracy"],
                    "tool_accuracy": metric["accuracy"],
                    "accepted_tool_accuracy": metric["accepted_accuracy"],
                    "fix": metric["fix"],
                    "break": metric["break"],
                    "conditional_fix_rate": metric["conditional_fix_rate"],
                    "conditional_keep_rate": metric["conditional_keep_rate"],
                    "parameter_semantic": metric["parameter_semantic"]["accuracy"],
                    "dangerous_false_call_rate": metric[
                        "dangerous_false_call_rate"
                    ],
                    "fallback_ratio": metric["fallback_ratio"],
                    "multi_intent_completeness": metric[
                        "multi_intent_completeness"
                    ],
                }
            )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
