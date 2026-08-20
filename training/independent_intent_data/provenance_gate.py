"""Fail-closed provenance gate for independent intent-head training inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from .generator import CATALOG_SHA256, DENIED_MARKERS, VERSION, assert_safe_path


class ProvenanceError(ValueError):
    """Raised when a dataset is not approved for training."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_training_input(root: Path, denied_hashes: set[str] | None = None) -> dict[str, Any]:
    try:
        assert_safe_path(root)
    except ValueError as exc:
        raise ProvenanceError(str(exc)) from exc
    manifest_path = root / "MANIFEST.json"
    if not manifest_path.is_file():
        raise ProvenanceError("independent MANIFEST.json is required")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    provenance = manifest.get("provenance", {})
    if manifest.get("dataset_version") != VERSION:
        raise ProvenanceError("unapproved dataset version")
    if provenance.get("catalog_sha256") != CATALOG_SHA256:
        raise ProvenanceError("unapproved catalog provenance")
    if provenance.get("evaluation_data_used") is not False:
        raise ProvenanceError("evaluation-blind provenance assertion is missing")
    file_paths = " ".join(
        str(metadata.get("path", "")).lower()
        for metadata in manifest.get("files", {}).values()
    )
    if any(marker in file_paths for marker in DENIED_MARKERS):
        raise ProvenanceError("evaluation marker found in a dataset file path")
    denied = denied_hashes or set()
    for name, metadata in manifest.get("files", {}).items():
        path = root / metadata["path"]
        if not path.is_file() or sha256(path) != metadata["sha256"]:
            raise ProvenanceError(f"manifest hash mismatch: {name}")
        if metadata["sha256"] in denied:
            raise ProvenanceError(f"denylisted evaluation hash: {name}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--denylist", type=Path)
    args = parser.parse_args()
    denied: set[str] = set()
    if args.denylist:
        denied = {
            line.strip().split()[0]
            for line in args.denylist.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    manifest = validate_training_input(args.dataset, denied)
    print(json.dumps({"accepted": True, "dataset_version": manifest["dataset_version"]}))


if __name__ == "__main__":
    main()
