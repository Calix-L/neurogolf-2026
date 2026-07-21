#!/usr/bin/env python3
"""Import hash-bound candidates from the completed parallel screen report."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import high_gain_gate as gate


ROOT = Path(__file__).resolve().parent


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", nargs="*", type=int)
    parser.add_argument("--all", action="store_true",
                        help="Import every passed task not already in the ledger")
    parser.add_argument("--report", type=Path,
                        default=ROOT / "agent_candidate_screen_results.json")
    args = parser.parse_args()

    report = json.loads(args.report.read_text())
    if report.get("baseline") != str(gate.BASELINE_DIR.relative_to(ROOT)):
        raise SystemExit(f"screen baseline {report.get('baseline')} != {gate.BASELINE_DIR}")
    rows = {int(row["task"]): row for row in report["passed"]}
    ledger_before = gate.load_ledger()
    requested = list(args.task)
    if args.all:
        requested.extend(
            task for task in sorted(rows)
            if f"task{task:03d}" not in ledger_before["accepted"]
        )
    requested = list(dict.fromkeys(requested))
    if not requested:
        raise SystemExit("no tasks selected")
    selected = []
    for task in requested:
        row = rows.get(task)
        if row is None:
            raise SystemExit(f"task{task:03d} is not in the passed screen set")
        passed, total = map(int, row["fixed"].split("/"))
        if not (
            row["status"] == "passed"
            and row["gate_passed"] is True
            and passed == total > 0
            and row["stress_executed"] >= 1000
            and row["stress_executed"] == row["stress_requested"]
            and row["stress_candidate_wrong"] == 0
            and row["stress_candidate_errors"] == 0
        ):
            raise SystemExit(f"task{task:03d} does not carry a complete passing attestation")
        candidate = ROOT / row["candidate"]
        baseline = gate.BASELINE_DIR / f"task{task:03d}.onnx"
        if digest(candidate) != row["candidate_sha256"]:
            raise SystemExit(f"candidate hash mismatch for task{task:03d}")
        if digest(baseline) != row["baseline_sha256"]:
            raise SystemExit(f"baseline hash mismatch for task{task:03d}")
        selected.append((task, row))

    with gate.LEDGER_LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = gate.load_ledger()
        for task, row in selected:
            ledger["accepted"][f"task{task:03d}"] = {
                "path": row["candidate"],
                "sha256": row["candidate_sha256"],
                "baseline_cost": row["baseline_cost"],
                "candidate_cost": row["candidate_cost"],
                "gain": row["gain_vs_v64"],
                "fixed_examples": int(row["fixed"].split("/")[1]),
                "arcgen_task": row["arcgen_task"],
                "stress_examples": row["stress_executed"],
                "stress_seed": 20260712,
                "stress_attestation": str(args.report.relative_to(ROOT)),
            }
        ledger["cumulative_gain"] = gate.ledger_gain(ledger)
        ledger["projected_local_points"] = (
            gate.BASELINE_LOCAL_POINTS + ledger["cumulative_gain"]
        )
        ledger["ready_to_submit"] = ledger["cumulative_gain"] >= 2.0
        temporary = gate.LEDGER.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(ledger, indent=2) + "\n")
        temporary.replace(gate.LEDGER)
        fcntl.flock(lock, fcntl.LOCK_UN)

    print(f"accepted={','.join(f'task{task:03d}' for task, _ in selected)}")
    print(f"cumulative_gain={ledger['cumulative_gain']:.12f}")
    print(f"projected_local_points={ledger['projected_local_points']:.12f}")


if __name__ == "__main__":
    main()
