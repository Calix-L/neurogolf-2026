#!/usr/bin/env python3
"""Rank rule-level rewrite targets by expected payoff per source complexity."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", default="full_audit_v86.csv")
    parser.add_argument("--raw-dir", default="external/google-code-golf-2025/compression/raw")
    parser.add_argument("--min-cost", type=int, default=4000)
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--exclude", default="2,8,15,18,54,79,100,133,157,158,161,177,187,188,198,202,205,233,286,366")
    parser.add_argument("--json")
    args = parser.parse_args()

    excluded = {int(value) for value in args.exclude.split(",") if value}
    raw_dir = ROOT / args.raw_dir
    rows = []
    with (ROOT / args.audit).open() as stream:
        for row in csv.DictReader(stream):
            task, cost = int(row["task"]), int(row["cost"])
            source = raw_dir / f"task{task:03d}.py"
            if task in excluded or cost < args.min_cost or not source.exists():
                continue
            source_bytes = source.stat().st_size
            # A 500-cost rewrite is a deliberately optimistic common target.
            # Short reference programs are generally much faster to translate.
            upper_gain = math.log(cost / 500)
            priority = upper_gain / math.sqrt(max(source_bytes, 1))
            rows.append({
                "task": task,
                "cost": cost,
                "raw_bytes": source_bytes,
                "upper_gain": upper_gain,
                "priority": priority,
                "source": str(source.relative_to(ROOT)),
            })
    rows.sort(key=lambda row: (-row["priority"], -row["cost"], row["task"]))
    rows = rows[: args.limit]
    if args.json:
        (ROOT / args.json).write_text(json.dumps(rows, indent=2) + "\n")
    print("task cost raw_bytes upper_gain priority")
    for row in rows:
        print(f"{row['task']:03d} {row['cost']:5d} {row['raw_bytes']:9d} "
              f"{row['upper_gain']:10.4f} {row['priority']:.6f}")


if __name__ == "__main__":
    main()
