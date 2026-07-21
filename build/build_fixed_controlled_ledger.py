#!/usr/bin/env python3
"""Select the cheapest fixed-set-verified workspace candidate per task.

This ledger is intentionally separate from the fresh-generalization ledger.  It
is used for controlled online probes after audit_candidates has verified every
selected model against all locally supplied official examples.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read_costs(path: Path) -> dict[int, int]:
    with path.open(newline="") as handle:
        return {int(row["task"]): int(row["cost"]) for row in csv.DictReader(handle)}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="v94")
    parser.add_argument("--baseline-points", type=float, default=7372.385809183287)
    parser.add_argument("--baseline-audit", type=Path, default=ROOT / "full_audit_v94.csv")
    parser.add_argument("--improvements", type=Path,
                        default=ROOT / "audit_all_workspace_vs_v93_improvements.csv")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "controlled_fixed_after_v94.json")
    args = parser.parse_args()

    costs = read_costs(args.baseline_audit)
    best: dict[int, dict] = {}
    with args.improvements.open(newline="") as handle:
        for row in csv.DictReader(handle):
            task, candidate_cost = int(row["task"]), int(row["cost"])
            path = ROOT / row["path"]
            if not path.is_file() or task not in costs or candidate_cost >= costs[task]:
                continue
            if task not in best or candidate_cost < int(best[task]["candidate_cost"]):
                best[task] = {
                    "path": str(path.relative_to(ROOT)),
                    "sha256": sha256(path),
                    "baseline_cost": costs[task],
                    "candidate_cost": candidate_cost,
                    "gain": math.log(costs[task] / candidate_cost),
                    "fixed_examples": int(row["examples"]),
                    "validation_mode": "official_fixed_set_controlled",
                    "source_audit": str(args.improvements.relative_to(ROOT)),
                }

    # Candidates produced after the broad index completed can be added here if
    # they have independent fixed+fresh evidence and beat the v94 model.
    extras = {
        367: ROOT / "solvers_agent_task367_global/task367_packed_extract.onnx",
    }
    for task, path in extras.items():
        if not path.is_file():
            continue
        # The official candidate cost is recorded by its gate result.
        candidate_cost = {367: 11926}[task]
        if candidate_cost >= costs[task]:
            continue
        best[task] = {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path),
            "baseline_cost": costs[task],
            "candidate_cost": candidate_cost,
            "gain": math.log(costs[task] / candidate_cost),
            "fixed_examples": 266,
            "validation_mode": "fixed_plus_fresh_relative_equivalence",
            "source_audit": "task367 global attestation",
        }

    cumulative = sum(item["gain"] for item in best.values())
    payload = {
        "baseline": args.baseline,
        "baseline_local_points": args.baseline_points,
        "submit_threshold_gain": 0.0,
        "accepted": {f"task{task:03d}": best[task] for task in sorted(best)},
        "cumulative_gain": cumulative,
        "projected_local_points": args.baseline_points + cumulative,
        "ready_to_submit": True,
        "mode": "controlled_fixed_set_probe",
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({
        "tasks": len(best),
        "cumulative_gain": cumulative,
        "projected_local_points": args.baseline_points + cumulative,
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
