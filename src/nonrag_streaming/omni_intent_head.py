"""Lightweight hierarchical intent heads attached to the Omni Thinker trunk.

The module consumes hidden states captured from the *same* forward calls used
for streaming generation.  It never owns or invokes a language-model backbone.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any


LEVELS = ("l0", "superclass", "toolset", "tool")


class HiddenStateAccumulator:
    """Session-local, generation-fenced mean pooling for streamed hidden states."""

    def __init__(self) -> None:
        self.generation = 0
        self._sum: Any = None
        self._count = 0

    def reset(self) -> int:
        self.generation += 1
        self._sum = None
        self._count = 0
        return self.generation

    def add(self, hidden: Any) -> None:
        # Pool on the model device and retain one hidden-size vector only.
        value = hidden.detach()
        if value.dim() == 3:
            value = value[0]
        row_sum = value.float().sum(dim=0)
        self._sum = row_sum if self._sum is None else self._sum + row_sum
        self._count += int(value.shape[0])

    def snapshot(self, generation: int | None = None) -> Any:
        if generation is not None and generation != self.generation:
            raise RuntimeError("stale intent generation")
        if self._sum is None or self._count <= 0:
            raise RuntimeError("no audio hidden states available")
        return (self._sum / self._count).detach()


class SharedOmniIntentHead:
    """Artifact-backed head matmuls over an already-computed Omni hidden vector."""

    def __init__(self, artifact: str | Path, taxonomy_path: str | Path, device: Any):
        import torch
        from torch import nn

        root = Path(artifact)
        metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        if metadata.get("backbone_family") != "Qwen3-Omni-30B-A3B":
            raise RuntimeError("intent artifact is not trained on Qwen3-Omni-30B-A3B")
        if metadata.get("feature_boundary") != "thinker_last_hidden_audio_stream":
            raise RuntimeError("intent artifact feature boundary does not match production")
        labels = metadata.get("labels")
        if not isinstance(labels, dict) or any(level not in labels for level in LEVELS):
            raise RuntimeError("intent artifact has incomplete labels")
        weights_path = root / "heads.pt"
        expected = str(metadata.get("heads_sha256") or "")
        if expected and hashlib.sha256(weights_path.read_bytes()).hexdigest() != expected:
            raise RuntimeError("intent head checksum mismatch")
        self.labels: dict[str, list[str]] = {
            level: [str(value) for value in labels[level]] for level in LEVELS
        }
        self.temperatures = {
            str(key): float(value)
            for key, value in metadata.get("temperatures", {}).items()
        }
        hidden_size = int(metadata["hidden_size"])
        self.heads = nn.ModuleDict(
            {
                level: nn.Linear(hidden_size, len(self.labels[level]))
                for level in LEVELS
            }
        )
        self.heads.load_state_dict(
            torch.load(weights_path, map_location="cpu", weights_only=True)
        )
        dtype = getattr(torch, str(metadata.get("dtype", "bfloat16")))
        self.heads.to(device=device, dtype=dtype).eval()
        self.device = device
        taxonomy = json.loads(Path(taxonomy_path).read_text(encoding="utf-8"))
        self.superclasses = {str(row["id"]) for row in taxonomy["superclasses"]}
        self.toolsets = {str(row["id"]): row for row in taxonomy["toolsets"]}
        self.tools = {str(row["id"]): row for row in taxonomy["tools"]}

    def _allowed(self, level: str, parent: str | None) -> set[str]:
        if level == "l0":
            return {"conversation", "subagent", "tool"}
        if level == "superclass":
            return self.superclasses
        if level == "toolset":
            return {
                key
                for key, row in self.toolsets.items()
                if str(row["superclass_id"]) == parent
            }
        return {
            key for key, row in self.tools.items() if str(row["toolset_id"]) == parent
        }

    def classify(self, pooled: Any) -> dict[str, Any]:
        import torch

        started = time.perf_counter()
        vector = pooled.to(device=self.device, dtype=next(self.heads.parameters()).dtype)
        with torch.inference_mode():
            logits = {level: self.heads[level](vector) for level in LEVELS}
        scaled = {
            level: logits[level].float()
            / max(self.temperatures.get(level, 1.0), 1e-6)
            for level in LEVELS
        }
        global_logp: dict[str, Any] = {
            "l0": torch.log_softmax(scaled["l0"], dim=0),
            "superclass": torch.log_softmax(scaled["superclass"], dim=0),
        }
        toolset_logp = torch.full_like(scaled["toolset"], float("-inf"))
        for parent_index, parent in enumerate(self.labels["superclass"]):
            indices = [
                index
                for index, label in enumerate(self.labels["toolset"])
                if label in self._allowed("toolset", parent)
            ]
            if indices:
                toolset_logp[indices] = global_logp["superclass"][
                    parent_index
                ] + torch.log_softmax(scaled["toolset"][indices], dim=0)
        global_logp["toolset"] = toolset_logp
        tool_logp = torch.full_like(scaled["tool"], float("-inf"))
        toolset_indices = {
            label: index for index, label in enumerate(self.labels["toolset"])
        }
        for parent in self.labels["toolset"]:
            indices = [
                index
                for index, label in enumerate(self.labels["tool"])
                if label in self._allowed("tool", parent)
            ]
            if indices:
                tool_logp[indices] = toolset_logp[
                    toolset_indices[parent]
                ] + torch.log_softmax(scaled["tool"][indices], dim=0)
        global_logp["tool"] = tool_logp
        matmul_ms = (time.perf_counter() - started) * 1000
        decisions: list[dict[str, Any]] = []
        parent: str | None = None
        for level in LEVELS:
            labels = self.labels[level]
            allowed = self._allowed(level, parent)
            indices = [index for index, label in enumerate(labels) if label in allowed]
            if not indices:
                raise RuntimeError(f"artifact has no authorized labels for {level}")
            values = scaled[level]
            local = values[indices]
            posterior = torch.softmax(local, dim=0)
            best = int(posterior.argmax())
            selected = labels[indices[best]]
            decisions.append(
                {
                    "level": level,
                    "id": selected,
                    "confidence": float(posterior[best]),
                    "latency_ms": matmul_ms if level == "l0" else 0.0,
                    "posteriors": {
                        labels[index]: float(probability)
                        for index, probability in zip(indices, posterior)
                    },
                    "logits": {
                        labels[index]: float(value)
                        for index, value in zip(indices, local)
                    },
                    "feature_source": "omni_audio_thinker_shared_forward",
                }
            )
            if level == "l0" and selected != "tool":
                break
            if level != "l0":
                parent = selected
        return {
            "decisions": decisions,
            "head_compute_ms": matmul_ms,
            "global_posteriors": {
                level: {
                    label: float(probability)
                    for label, probability in zip(
                        self.labels[level], global_logp[level].exp()
                    )
                }
                for level in LEVELS
            },
            "global_logits": {
                level: {
                    label: float(value)
                    for label, value in zip(self.labels[level], global_logp[level])
                }
                for level in LEVELS
            },
        }
