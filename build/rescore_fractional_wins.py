#!/usr/bin/env python3
"""Re-score fractional public-pool hits with the official local profiler."""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path

from audit_candidates import load_examples
from local_scorer import score_onnx

ROOT = Path(__file__).resolve().parent


def score(job: tuple[int, str, str]) -> dict:
    task, sha256, rel = job
    result = {"task": task, "sha256": sha256, "path": rel}
    try:
        result.update(score_onnx(str(ROOT / rel), load_examples(task)[0][0]))
    except Exception as exc:
        result.update(status=f"error:{type(exc).__name__}", error=str(exc)[:300],
                      points=0.0, cost=None)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="?", default="fractional_public_pool_v252.json")
    ap.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 1))
    ap.add_argument("--output", default="fractional_public_pool_v252_official.json")
    args = ap.parse_args()
    raw = json.loads((ROOT / args.input).read_text())
    jobs, meta = [], {}
    for row in raw["wins"]:
        key = (row["task"], row["sha256"])
        if key not in meta:
            meta[key] = row
            jobs.append((row["task"], row["sha256"], row["path"]))
    print(f"official scoring {len(jobs)} unique hits", flush=True)
    rows = []
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=10) as pool:
        for index, row in enumerate(pool.imap_unordered(score, jobs), 1):
            rows.append(row)
            if index % 25 == 0 or index == len(jobs):
                print(f"scored {index}/{len(jobs)}", flush=True)
    wins = []
    for row in rows:
        old = meta[(row["task"], row["sha256"])]
        row.update(correct=old["correct"], examples=old["examples"],
                   fraction=old["fraction"], aliases=old["aliases"],
                   baseline_cost=old["baseline_cost"],
                   baseline_points=old["baseline_points"])
        row["fractional_points"] = row.get("points", 0.0) * row["fraction"]
        row["estimated_gain"] = row["fractional_points"] - row["baseline_points"]
        if row.get("status") == "ok" and row["estimated_gain"] >= raw["min_gain"]:
            wins.append(row)
    wins.sort(key=lambda x: (-x["estimated_gain"], x["task"], x["cost"]))
    report = {
        "onnxruntime": raw["onnxruntime"], "baseline": raw["baseline"],
        "source": args.input, "min_gain": raw["min_gain"],
        "scored": len(rows), "winner_count": len(wins), "wins": wins,
        "status_counts": {status: sum(r.get("status") == status for r in rows)
                          for status in sorted({r.get("status") for r in rows})},
    }
    (ROOT / args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(f"official winners={len(wins)} output={args.output}")
    for row in wins:
        print(f"task{row['task']:03d} {row['estimated_gain']:+.4f} "
              f"acc={row['correct']}/{row['examples']} "
              f"cost={row['baseline_cost']}->{row['cost']} {row['path']}")


if __name__ == "__main__":
    main()
