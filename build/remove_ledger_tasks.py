#!/usr/bin/env python3
"""Atomically back out unsafe rolling-ledger tasks."""

import argparse
import fcntl
import json

import high_gain_gate as gate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", nargs="+", type=int)
    parser.add_argument("--reason", required=True)
    args = parser.parse_args()
    removed = []
    with gate.LEDGER_LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = gate.load_ledger()
        for task in args.task:
            key = f"task{task:03d}"
            row = ledger["accepted"].pop(key, None)
            if row is not None:
                removed.append({"task": key, "gain": row["gain"], "reason": args.reason})
        ledger.setdefault("rejected_after_accept", []).extend(removed)
        ledger["cumulative_gain"] = gate.ledger_gain(ledger)
        ledger["projected_local_points"] = (
            gate.BASELINE_LOCAL_POINTS + ledger["cumulative_gain"]
        )
        ledger["ready_to_submit"] = ledger["cumulative_gain"] >= 2.0
        temporary = gate.LEDGER.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(ledger, indent=2) + "\n")
        temporary.replace(gate.LEDGER)
        fcntl.flock(lock, fcntl.LOCK_UN)
    print(f"removed={','.join(row['task'] for row in removed)}")
    print(f"cumulative_gain={ledger['cumulative_gain']:.12f}")
    print(f"projected_local_points={ledger['projected_local_points']:.12f}")


if __name__ == "__main__":
    main()
