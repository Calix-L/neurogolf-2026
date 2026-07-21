#!/usr/bin/env python3
"""Materialize and hash-check a rolling candidate directory."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ledger = json.loads(args.ledger.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    expected = [f"task{task:03d}.onnx" for task in range(1, 401)]
    for name in expected:
        shutil.copy2(args.baseline / name, args.output / name)
    for task, row in ledger["accepted"].items():
        target = args.output / f"{task}.onnx"
        shutil.copy2(row["path"], target)
        actual = digest(target)
        if actual != row["sha256"]:
            raise SystemExit(f"hash mismatch for {task}: {actual} != {row['sha256']}")
    actual_names = sorted(path.name for path in args.output.glob("task*.onnx"))
    if actual_names != expected:
        raise SystemExit("output directory does not contain exactly task001..task400")
    print(f"models=400 accepted={len(ledger['accepted'])}")
    print(f"cumulative_gain={ledger['cumulative_gain']:.12f}")
    print(f"projected_local_points={ledger['projected_local_points']:.12f}")


if __name__ == "__main__":
    main()
