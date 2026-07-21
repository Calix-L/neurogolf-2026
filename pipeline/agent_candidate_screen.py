#!/usr/bin/env python3
"""Screen unaccepted 7300+ candidates without touching the rolling ledger."""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import json
import subprocess
import sys
import threading
from pathlib import Path


ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / "audit_zealous7300_vs_v58.json"
CANDIDATES = ROOT / "datasets/zealous9230_neurogolf7300/submission7300+"
BASELINE = ROOT / "tmp_v64"
REPORT = ROOT / "agent_candidate_screen_results.json"
JSONL = ROOT / "agent_candidate_screen_results.jsonl"
WRITE_LOCK = threading.Lock()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def accepted_tasks() -> set[int]:
    accepted: set[int] = set()
    for path in ROOT.glob("rolling_after_v*.json"):
        data = json.loads(path.read_text())
        accepted.update(int(name[4:]) for name in data.get("accepted", {}))
    return accepted


def generator_ids() -> dict[int, str]:
    sys.path.insert(0, str(ROOT / "external/ARC-GEN"))
    import task_list  # pylint: disable=import-error,import-outside-toplevel

    return {index: task_id for index, task_id in enumerate(task_list.task_list(), 1)}


def append_row(row: dict) -> None:
    with WRITE_LOCK:
        with JSONL.open("a") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")


def run_one(item: dict, task_id: str, samples: int, stress_workers: int) -> dict:
    task = int(item["task"])
    candidate = Path(item["path"])
    baseline = BASELINE / f"task{task:03d}.onnx"
    row = {
        "task": task,
        "arcgen_task": task_id,
        "candidate": str(candidate),
        "candidate_sha256": sha256(candidate),
        "baseline_sha256": sha256(baseline),
        "audit_gain_vs_v58": float(item["gain"]),
        "audit_candidate_cost": int(item["cost"]),
    }
    if row["candidate_sha256"] == row["baseline_sha256"]:
        row.update(status="already_in_baseline", gate_passed=False)
        append_row(row)
        return row

    gate = subprocess.run(
        [sys.executable, str(ROOT / "high_gain_gate.py"), str(task), str(candidate)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if gate.returncode:
        row.update(status="fixed_or_score_error", gate_passed=False,
                   error=(gate.stderr or gate.stdout)[-2000:])
        append_row(row)
        return row
    try:
        fixed = json.loads(gate.stdout)
    except json.JSONDecodeError as exc:
        row.update(status="gate_parse_error", gate_passed=False,
                   error=f"{exc}: {gate.stdout[-2000:]}")
        append_row(row)
        return row
    row.update(
        baseline_cost=int(fixed["baseline_cost"]),
        candidate_cost=int(fixed["candidate_cost"]),
        gain_vs_v64=float(fixed["gain"]),
        fixed=fixed["fixed"],
    )
    if not fixed["gate_passed"]:
        row.update(status="fixed_or_gain_rejected", gate_passed=False)
        append_row(row)
        return row

    stress = subprocess.run(
        [
            sys.executable,
            str(ROOT / "stress_truth_arcgen.py"),
            "--generator", task_id,
            "--baseline", str(baseline),
            "--candidate", str(candidate),
            "--samples", str(samples),
            "--workers", str(stress_workers),
            "--seed", "20260712",
            "--candidate-only",
            "--stop-on-failure",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if stress.returncode:
        row.update(status="stress_error", gate_passed=False,
                   error=(stress.stderr or stress.stdout)[-2000:])
        append_row(row)
        return row
    lines = [line for line in stress.stdout.splitlines() if line.strip()]
    try:
        counts = ast.literal_eval(lines[0])
        first_failures = ast.literal_eval(lines[1])["candidate_first_failures"]
    except (ValueError, SyntaxError, IndexError, KeyError) as exc:
        row.update(status="stress_parse_error", gate_passed=False,
                   error=f"{exc}: {stress.stdout[-2000:]}")
        append_row(row)
        return row
    failures = int(counts["candidate_wrong"] + counts["candidate_errors"])
    row.update(
        stress_requested=samples,
        stress_executed=int(counts["samples"]),
        stress_candidate_wrong=int(counts["candidate_wrong"]),
        stress_candidate_errors=int(counts["candidate_errors"]),
        stress_first_failures=first_failures,
        status="passed" if failures == 0 and counts["samples"] == samples else "failed",
        gate_passed=failures == 0 and counts["samples"] == samples,
    )
    append_row(row)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--parallel-tasks", type=int, default=16)
    parser.add_argument("--stress-workers", type=int, default=4)
    args = parser.parse_args()

    audit = json.loads(AUDIT.read_text())
    accepted = accepted_tasks()
    items = [item for item in audit["improvements"] if int(item["task"]) not in accepted]
    ids = generator_ids()
    JSONL.write_text("")
    rows: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel_tasks) as pool:
        futures = [
            pool.submit(run_one, item, ids[int(item["task"])], args.samples,
                        args.stress_workers)
            for item in items
        ]
        for future in concurrent.futures.as_completed(futures):
            rows.append(future.result())
    rows.sort(key=lambda row: (-float(row.get("gain_vs_v64", -1)), row["task"]))
    passed = [row for row in rows if row["gate_passed"]]
    failed = [row for row in rows if not row["gate_passed"]]
    cumulative = 0.0
    queue = []
    for row in passed:
        cumulative += float(row["gain_vs_v64"])
        queue.append({"task": row["task"], "gain": row["gain_vs_v64"],
                      "cumulative_gain": cumulative})
    report = {
        "baseline": "tmp_v64",
        "source_audit": AUDIT.name,
        "source_candidates": str(CANDIDATES.relative_to(ROOT)),
        "samples_requested_per_candidate": args.samples,
        "parallel_tasks": args.parallel_tasks,
        "stress_workers_per_task": args.stress_workers,
        "accepted_tasks_excluded": sorted(accepted),
        "screened_count": len(rows),
        "passed_count": len(passed),
        "failed_or_skipped_count": len(failed),
        "safe_independent_gain_sum": sum(float(row["gain_vs_v64"]) for row in passed),
        "safe_gain_queue": queue,
        "passed": passed,
        "failed_or_skipped": failed,
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in
                      ("screened_count", "passed_count", "failed_or_skipped_count",
                       "safe_independent_gain_sum")}, indent=2))


if __name__ == "__main__":
    main()
