#!/usr/bin/env python3
"""Materialize and verify a rolling model directory from its JSON ledger."""

from __future__ import annotations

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
    if args.output.exists():
        shutil.rmtree(args.output)
    shutil.copytree(args.baseline, args.output)

    for task, row in sorted(ledger["accepted"].items()):
        source = Path(row["path"])
        if not source.is_absolute():
            source = args.ledger.resolve().parent / source
        if digest(source) != row["sha256"]:
            raise SystemExit(f"ledger SHA mismatch: {task} {source}")
        target = args.output / f"{task}.onnx"
        shutil.copy2(source, target)
        if digest(target) != row["sha256"]:
            raise SystemExit(f"copied SHA mismatch: {task} {target}")

    models = sorted(args.output.glob("task*.onnx"))
    if len(models) != 400:
        raise SystemExit(f"expected 400 models, found {len(models)}")
    print(f"materialized {len(models)} models with {len(ledger['accepted'])} overrides")


if __name__ == "__main__":
    main()
