#!/usr/bin/env python3
"""Prove a rolling directory from an audited baseline plus gated overrides."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--baseline-audit", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ledger = json.loads(args.ledger.read_text())
    rows = {int(row["task"]): row for row in csv.DictReader(args.baseline_audit.open())}
    if len(rows) != 400 or any(row["status"] != "ok" for row in rows.values()):
        raise SystemExit("baseline audit is not a clean 400-task audit")
    accepted = {int(task.removeprefix("task")): row
                for task, row in ledger["accepted"].items()}
    unchanged_verified = 0
    for task in range(1, 401):
        name = f"task{task:03d}.onnx"
        candidate = args.models / name
        if task in accepted:
            if digest(candidate) != accepted[task]["sha256"]:
                raise SystemExit(f"override hash mismatch for {name}")
        else:
            if digest(candidate) != digest(args.baseline / name):
                raise SystemExit(f"unchanged model differs for {name}")
            unchanged_verified += 1

    total = sum(float(row["points"]) for row in rows.values())
    for task, row in accepted.items():
        baseline_cost = int(rows[task]["cost"])
        if baseline_cost != int(row["baseline_cost"]):
            raise SystemExit(f"baseline cost mismatch for task{task:03d}")
        total += math.log(baseline_cost / int(row["candidate_cost"]))
    expected = float(ledger["projected_local_points"])
    if abs(total - expected) >= 1e-9:
        raise SystemExit(f"total mismatch: {total} != {expected}")
    report = {
        "status": "passed",
        "method": "audited baseline plus hash-proven independent overrides",
        "baseline": str(args.baseline),
        "baseline_audit": str(args.baseline_audit),
        "models": 400,
        "unchanged_hash_verified": unchanged_verified,
        "override_hash_verified": len(accepted),
        "bad": 0,
        "local_points": total,
        "expected_local_points": expected,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
