#!/usr/bin/env python3
"""Create a clearly labelled combined ledger for controlled online probes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", required=True, type=Path)
    parser.add_argument("--risk", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    ledger = json.loads(args.strict.read_text())
    risks = json.loads(args.risk.read_text())
    for name, row in risks["candidates"].items():
        path = ROOT / row["path"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row["sha256"]:
            raise SystemExit(f"risk hash mismatch: {name}")
        gain = math.log(int(row["baseline_cost"]) / int(row["candidate_cost"]))
        ledger["accepted"][name] = {
            "path": row["path"],
            "sha256": digest,
            "baseline_cost": int(row["baseline_cost"]),
            "candidate_cost": int(row["candidate_cost"]),
            "gain": gain,
            "fixed_examples": int(row["fixed_total"]),
            "stress_examples": int(row["stress_examples"]),
            "stress_mode": "controlled_risk_truth_improvement",
            "candidate_wrong": int(row["candidate_wrong"]),
            "baseline_wrong": int(row["baseline_wrong"]),
            "policy": row["policy"],
        }
    ledger["strict_source_ledger"] = str(args.strict)
    ledger["contains_controlled_risk"] = True
    ledger["cumulative_gain"] = sum(float(row["gain"]) for row in ledger["accepted"].values())
    ledger["projected_local_points"] = float(ledger["baseline_local_points"]) + ledger["cumulative_gain"]
    ledger["ready_to_submit"] = ledger["cumulative_gain"] >= float(ledger["submit_threshold_gain"])
    args.output.write_text(json.dumps(ledger, indent=2) + "\n")
    print(f"accepted={len(ledger['accepted'])}")
    print(f"cumulative_gain={ledger['cumulative_gain']:.12f}")
    print(f"ready_to_submit={ledger['ready_to_submit']}")


if __name__ == "__main__":
    main()
