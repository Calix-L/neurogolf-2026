#!/usr/bin/env python3
"""Search all local public packs for fractional-score winners.

This differs from :mod:`audit_candidates`: imperfect models are retained when
their lower cost more than pays for their fixed-corpus error rate.  Models are
deduplicated by task and SHA256, and evaluation stops as soon as the requested
minimum gain is mathematically impossible.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from audit_candidates import load_examples
from local_scorer import _sanitize
from solvers.opt_common import fast_cost


ROOT = Path(__file__).resolve().parent


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def points(cost: int) -> float:
    return max(1.0, 25.0 - math.log(max(1, cost)))


def evaluate(job: tuple[int, str, str, int, float, int]) -> dict:
    task, sha256, rel, cost, baseline_points, min_gain = job
    path = ROOT / rel
    examples = load_examples(task)
    result = {
        "task": task, "sha256": sha256, "path": rel, "cost": cost,
        "points": points(cost), "examples": len(examples), "correct": 0,
        "errors": 0, "status": "unknown",
    }
    try:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        model = _sanitize(onnx.load(path))
        if model is None:
            raise ValueError("sanitize failed")
        sess = ort.InferenceSession(model.SerializeToString(), sess_options=opts,
                                    providers=["CPUExecutionProvider"])
        # Need this many correct examples to clear the requested gain.  Stop
        # when the remaining examples cannot reach that count.
        needed = math.ceil((baseline_points + min_gain / 1000.0) /
                           result["points"] * len(examples) - 1e-12)
        for index, (inp, expected) in enumerate(examples):
            try:
                actual = sess.run(["output"], {"input": inp})[0]
                result["correct"] += int(np.array_equal(actual > 0.0, expected > 0.0))
            except Exception:
                result["errors"] += 1
            remaining = len(examples) - index - 1
            if result["correct"] + remaining < needed:
                result["status"] = "early_reject"
                break
        else:
            result["status"] = "ok"
        result["fraction"] = result["correct"] / len(examples)
        result["fractional_points"] = result["points"] * result["fraction"]
        result["estimated_gain"] = result["fractional_points"] - baseline_points
        return result
    except Exception as exc:
        result.update(status=f"error:{type(exc).__name__}", error=str(exc)[:300],
                      fraction=0.0, fractional_points=0.0,
                      estimated_gain=-baseline_points)
        return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="tmp_v252_exact_rolling")
    ap.add_argument("--root", action="append", dest="roots")
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    ap.add_argument("--min-gain", type=float, default=0.2)
    ap.add_argument("--output", default="fractional_public_pool_v252.json")
    args = ap.parse_args()
    roots = args.roots or ["bundles", "datasets", "external", "public_artifacts"]
    baseline = ROOT / args.baseline

    base = {}
    for task in range(1, 401):
        path = baseline / f"task{task:03d}.onnx"
        cost = int(fast_cost(path.read_bytes()))
        base[task] = {"cost": cost, "points": points(cost), "sha256": digest(path)}

    candidates: dict[int, dict[str, dict]] = defaultdict(dict)
    for root_name in roots:
        scan = ROOT / root_name
        if not scan.exists():
            continue
        for path in scan.rglob("task*.onnx"):
            if "phixbugs" in str(path).lower():
                continue
            stem = path.stem
            if len(stem) != 7 or not stem.startswith("task") or not stem[4:].isdigit():
                continue
            task = int(stem[4:])
            if not 1 <= task <= 400:
                continue
            sha256 = digest(path)
            if sha256 == base[task]["sha256"]:
                continue
            rel = str(path.relative_to(ROOT))
            item = candidates[task].setdefault(sha256, {"path": rel, "aliases": []})
            if rel != item["path"] and len(item["aliases"]) < 20:
                item["aliases"].append(rel)

    jobs = []
    bad_static = 0
    for task, items in candidates.items():
        for sha256, item in items.items():
            try:
                cost = int(fast_cost((ROOT / item["path"]).read_bytes()))
            except Exception:
                bad_static += 1
                continue
            item["cost"] = cost
            # A cheaper raw score is necessary for an imperfect candidate.
            if cost >= base[task]["cost"]:
                continue
            jobs.append((task, sha256, item["path"], cost,
                         base[task]["points"], int(round(args.min_gain * 1000))))

    print(f"unique={sum(map(len, candidates.values()))} jobs={len(jobs)} "
          f"bad_static={bad_static}", flush=True)
    rows = []
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=30) as pool:
        for index, row in enumerate(pool.imap_unordered(evaluate, jobs, chunksize=1), 1):
            rows.append(row)
            if index % 100 == 0 or index == len(jobs):
                print(f"evaluated {index}/{len(jobs)}", flush=True)

    wins = []
    for row in rows:
        if row["status"] == "ok" and row["estimated_gain"] >= args.min_gain:
            row = dict(row)
            row["baseline_cost"] = base[row["task"]]["cost"]
            row["baseline_points"] = base[row["task"]]["points"]
            row["aliases"] = candidates[row["task"]][row["sha256"]]["aliases"]
            wins.append(row)
    wins.sort(key=lambda x: (-x["estimated_gain"], x["task"], x["cost"]))
    report = {
        "onnxruntime": ort.__version__, "baseline": args.baseline,
        "roots": roots, "min_gain": args.min_gain, "unique": sum(map(len, candidates.values())),
        "jobs": len(jobs), "winner_count": len(wins), "wins": wins,
        "status_counts": {status: sum(r["status"] == status for r in rows)
                          for status in sorted({r["status"] for r in rows})},
    }
    (ROOT / args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(f"winners={len(wins)} output={args.output}")
    for row in wins[:100]:
        print(f"task{row['task']:03d} {row['estimated_gain']:+.4f} "
              f"acc={row['correct']}/{row['examples']} "
              f"cost={row['baseline_cost']}->{row['cost']} {row['path']}")


if __name__ == "__main__":
    main()
