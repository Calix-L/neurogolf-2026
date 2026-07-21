#!/usr/bin/env python3
"""Second-seed ARC-GEN truth stress for v84's accepted zealous7300 models."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import traceback
from pathlib import Path

from agent_stress_valid import worker


ROOT = Path(__file__).resolve().parent


def stress_one(job: tuple[str, str, str, int, int]) -> dict:
    task, generator, candidate_path, base_seed, wanted = job
    task_number = int(task.removeprefix("task"))
    aggregate = {
        "task": task,
        "generator": generator,
        "candidate": candidate_path,
        "seed": base_seed + task_number * 1009,
        "requested_valid": wanted,
        "valid": 0,
        "attempts": 0,
        "generator_errors": 0,
        "ineligible": 0,
        "wrong": 0,
        "runtime_errors": 0,
        "first_failures": [],
        "rounds": 0,
        "worker_exception": None,
    }
    # A generator can emit grids outside the competition's 30x30 contract. Run
    # further independent chunks until `wanted` eligible examples are actually
    # checked, instead of treating such examples as candidate failures.
    while aggregate["valid"] < wanted and aggregate["rounds"] < 20:
        round_seed = aggregate["seed"] + aggregate["rounds"] * 1_000_003
        remaining = wanted - aggregate["valid"]
        aggregate["rounds"] += 1
        try:
            row = worker((generator, candidate_path, round_seed, remaining, False))
        except Exception:
            aggregate["worker_exception"] = traceback.format_exc(limit=8)
            break
        for key in ("valid", "attempts", "generator_errors", "ineligible",
                    "wrong", "runtime_errors"):
            aggregate[key] += row[key]
        if row["first_failure"] is not None:
            aggregate["first_failures"].append(row["first_failure"])
        if row["valid"] == 0:
            break
    aggregate["complete"] = aggregate["valid"] == wanted
    aggregate["safe"] = (
        aggregate["complete"]
        and aggregate["wrong"] == 0
        and aggregate["runtime_errors"] == 0
        and aggregate["worker_exception"] is None
    )
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", default="rolling_after_v64.json")
    parser.add_argument("--models", default="tmp_v84")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2027071200)
    parser.add_argument("--jsonl", default="v84_second_seed_results.jsonl")
    parser.add_argument("--json", default="v84_second_seed_results.json")
    args = parser.parse_args()

    ledger_path = ROOT / args.ledger
    models = ROOT / args.models
    ledger = json.loads(ledger_path.read_text())
    selected = []
    metadata = {}
    for task, accepted in sorted(ledger["accepted"].items()):
        if "zealous9230_neurogolf7300" not in accepted["path"]:
            continue
        candidate = models / f"{task}.onnx"
        actual_sha256 = hashlib.sha256(candidate.read_bytes()).hexdigest()
        metadata[task] = {
            "ledger_path": accepted["path"],
            "ledger_sha256": accepted["sha256"],
            "candidate_sha256": actual_sha256,
            "matches_ledger_sha256": actual_sha256 == accepted["sha256"],
        }
        selected.append((task, accepted["arcgen_task"], str(candidate),
                         args.seed, args.samples))

    jsonl_path = ROOT / args.jsonl
    rows = []
    with jsonl_path.open("w") as stream:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(stress_one, job): job[0] for job in selected}
            for future in concurrent.futures.as_completed(futures):
                task = futures[future]
                try:
                    row = future.result()
                except Exception:
                    row = {
                        "task": task,
                        "safe": False,
                        "complete": False,
                        "worker_exception": traceback.format_exc(limit=8),
                    }
                row.update(metadata[task])
                rows.append(row)
                stream.write(json.dumps(row, sort_keys=True) + "\n")
                stream.flush()
                print(json.dumps({
                    "done": len(rows), "total": len(selected), "task": task,
                    "safe": row["safe"], "valid": row.get("valid"),
                    "wrong": row.get("wrong"),
                    "runtime_errors": row.get("runtime_errors"),
                }), flush=True)

    rows.sort(key=lambda row: row["task"])
    unsafe = [row["task"] for row in rows if not row["safe"]]
    report = {
        "ledger": str(ledger_path.relative_to(ROOT)),
        "models": str(models.relative_to(ROOT)),
        "selection": "accepted path contains zealous9230_neurogolf7300",
        "seed_scheme": f"{args.seed} + task_number * 1009 (+ retry_round * 1000003)",
        "requested_valid_per_task": args.samples,
        "parallel_tasks": args.workers,
        "candidate_count": len(rows),
        "safe_count": sum(row["safe"] for row in rows),
        "unsafe_count": len(unsafe),
        "unsafe_tasks": unsafe,
        "candidate_wrong_total": sum(row.get("wrong", 0) for row in rows),
        "runtime_error_total": sum(row.get("runtime_errors", 0) for row in rows),
        "incomplete_tasks": [row["task"] for row in rows if not row.get("complete")],
        "hash_mismatch_tasks": [
            row["task"] for row in rows if not row["matches_ledger_sha256"]
        ],
        "results": rows,
    }
    (ROOT / args.json).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in (
        "candidate_count", "safe_count", "unsafe_count", "unsafe_tasks",
        "candidate_wrong_total", "runtime_error_total", "incomplete_tasks",
        "hash_mismatch_tasks")}, indent=2))


if __name__ == "__main__":
    main()
