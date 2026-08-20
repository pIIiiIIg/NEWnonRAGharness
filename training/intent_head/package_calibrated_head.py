"""Package immutable head weights with Omni calibration temperatures."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads(
        (args.artifact / "metadata.json").read_text(encoding="utf-8")
    )
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    if calibration.get("backbone_family") != "Qwen3-Omni-30B-A3B":
        raise RuntimeError("only Omni calibration can package this head")
    args.output.mkdir(parents=True, exist_ok=False)
    weights = args.output / "heads.pt"
    shutil.copy2(args.artifact / "heads.pt", weights)
    metadata.update(
        {
            "temperatures": calibration["temperatures"],
            "heads_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            "calibration_split_id": calibration["frontier_policy"][
                "calibration_split_id"
            ],
        }
    )
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
