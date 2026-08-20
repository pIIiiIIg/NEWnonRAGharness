"""Minimal deployable Intent Head sidecar."""

from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModel, AutoTokenizer

from model import HierarchicalIntentHead


class Predictor:
    def __init__(self, artifact: Path, taxonomy_path: Path) -> None:
        metadata = json.loads((artifact / "metadata.json").read_text(encoding="utf-8"))
        self.labels: dict[str, list[str]] = metadata["labels"]
        calibration_path = artifact / "calibration.json"
        self.temperatures = (
            json.loads(calibration_path.read_text(encoding="utf-8")).get(
                "temperatures", {}
            )
            if calibration_path.exists()
            else {}
        )
        self.taxonomy = json.loads(taxonomy_path.read_text(encoding="utf-8"))
        self.tokenizer = AutoTokenizer.from_pretrained(artifact / "tokenizer")
        dtype = getattr(torch, metadata.get("training", {}).get("dtype", "bfloat16"))
        backbone = AutoModel.from_pretrained(
            metadata["base_model"], trust_remote_code=True, dtype=dtype
        )
        self.model = HierarchicalIntentHead(
            backbone,
            metadata["hidden_size"],
            {key: len(value) for key, value in self.labels.items()},
        )
        self.model.heads.load_state_dict(
            torch.load(artifact / "heads.pt", map_location="cpu", weights_only=True)
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(device=self.device, dtype=dtype).eval()
        self.toolsets = {row["id"]: row for row in self.taxonomy["toolsets"]}
        self.tools = {row["id"]: row for row in self.taxonomy["tools"]}

    def _allowed(self, level: str, parent: str | None) -> set[str]:
        if level == "l0":
            return {"conversation", "tool", "subagent"}
        if level == "superclass":
            return {row["id"] for row in self.taxonomy["superclasses"]}
        if level == "toolset":
            return {
                row["id"]
                for row in self.taxonomy["toolsets"]
                if row["superclass_id"] == parent
            }
        return {
            row["id"]
            for row in self.taxonomy["tools"]
            if row["toolset_id"] == parent
        }

    def classify(self, query: str) -> list[dict[str, Any]]:
        encoded = self.tokenizer(
            query, return_tensors="pt", truncation=True, max_length=128
        )
        started = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(
                encoded["input_ids"].to(self.device),
                encoded["attention_mask"].to(self.device),
            )
        latency = (time.perf_counter() - started) * 1000
        decisions: list[dict[str, Any]] = []
        parent: str | None = None
        for level in ("l0", "superclass", "toolset", "tool"):
            allowed = self._allowed(level, parent)
            label_ids = [
                index
                for index, label in enumerate(self.labels[level])
                if label in allowed
            ]
            if not label_ids:
                raise RuntimeError(f"artifact has no allowed labels for {level}")
            temperature = max(1e-6, float(self.temperatures.get(level, 1.0)))
            global_logits = logits[level][0] / temperature
            global_probabilities = torch.softmax(global_logits, dim=0)
            selected_logits = global_logits[label_ids]
            probabilities = torch.softmax(selected_logits, dim=0)
            local_index = int(probabilities.argmax())
            selected = self.labels[level][label_ids[local_index]]
            row = {
                "level": level,
                "id": selected,
                "confidence": float(probabilities[local_index]),
                "latency_ms": latency if level == "l0" else 0.0,
                "posteriors": {
                    label: float(probability)
                    for label, probability in zip(
                        self.labels[level], global_probabilities
                    )
                },
                "logits": {
                    label: float(value)
                    for label, value in zip(self.labels[level], global_logits)
                },
            }
            if level == "tool":
                row["tool_posteriors"] = {
                    label: float(probability)
                    for label, probability in zip(
                        self.labels[level], global_probabilities
                    )
                }
                row["tool_logits"] = {
                    label: float(value)
                    for label, value in zip(self.labels[level], global_logits)
                }
            decisions.append(
                row
            )
            if level == "l0" and selected != "tool":
                break
            parent = selected if level != "l0" else None
        return decisions


def handler_factory(predictor: Predictor) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/v1/classify":
                self.send_error(404)
                return
            length = int(self.headers.get("content-length", "0"))
            try:
                payload = json.loads(self.rfile.read(length))
                decisions = predictor.classify(str(payload["query"]))
                body = json.dumps({"decisions": decisions}).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as exc:
                self.send_error(400, str(exc))

        def log_message(self, format: str, *args: object) -> None:
            return

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=22610)
    args = parser.parse_args()
    server = ThreadingHTTPServer(
        (args.host, args.port), handler_factory(Predictor(args.artifact, args.taxonomy))
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
