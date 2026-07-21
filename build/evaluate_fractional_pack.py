"""Estimate fractional-score value of a candidate 400-task ONNX pack.

Unlike ``audit_candidates.py``, this intentionally evaluates every fixed
example after a mismatch.  NeuroGolf awards the cost score multiplied by the
private exact-match fraction, so a much cheaper imperfect model can beat an
expensive exact one.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from audit_candidates import load_examples
from local_scorer import _sanitize
from solvers.opt_common import fast_cost


ROOT = Path(__file__).resolve().parent


def evaluate(job: tuple[int, str, str, bool]) -> dict:
    task, baseline_dir, candidate_dir, assume_baseline_exact = job
    examples = load_examples(task)
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1

    result: dict = {"task": task, "examples": len(examples)}
    for label, directory in (("baseline", baseline_dir), ("candidate", candidate_dir)):
        path = ROOT / directory / f"task{task:03d}.onnx"
        try:
            model = _sanitize(onnx.load(path))
            if model is None:
                raise ValueError("sanitize failed")
            if label == "baseline" and assume_baseline_exact:
                correct, errors = len(examples), 0
            else:
                session = ort.InferenceSession(
                    model.SerializeToString(), sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
                correct = errors = 0
                for inp, expected in examples:
                    try:
                        actual = session.run(["output"], {"input": inp})[0]
                        correct += int(np.array_equal(actual > 0.0, expected > 0.0))
                    except Exception:
                        errors += 1
            # The official profiler is deliberately not invoked here: doing so
            # inside many workers lets each ORT profiler create a large thread
            # pool.  ``fast_cost`` mirrors the static memory+parameter metric
            # and is sufficient for ranking fractional candidates; finalists
            # are re-scored with ``local_scorer`` before submission.
            cost = int(fast_cost(path.read_bytes()))
            points = max(1.0, 25.0 - math.log(max(1, cost)))
            result[label] = {
                "correct": correct,
                "errors": errors,
                "fraction": correct / len(examples),
                "status": "ok",
                "cost": cost,
                "points": points,
                "fractional_points": points * correct / len(examples),
            }
        except Exception as exc:
            result[label] = {
                "correct": 0, "errors": len(examples), "fraction": 0.0,
                "status": f"error:{type(exc).__name__}", "error": str(exc)[:300],
                "cost": None, "points": 0.0, "fractional_points": 0.0,
            }
    result["estimated_gain"] = (
        result["candidate"]["fractional_points"]
        - result["baseline"]["fractional_points"]
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate")
    parser.add_argument("--baseline", default="tmp_v251_exact_rolling")
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    parser.add_argument("--output", default="fractional_pack_audit.json")
    parser.add_argument("--assume-baseline-exact", action="store_true",
                        help="Conservative fast screen: skip baseline inference and use 100%% accuracy")
    args = parser.parse_args()

    jobs = [
        (task, args.baseline, args.candidate, args.assume_baseline_exact)
        for task in range(1, 401)
    ]
    rows = []
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=20) as pool:
        for index, row in enumerate(pool.imap_unordered(evaluate, jobs), 1):
            rows.append(row)
            if index % 25 == 0 or index == len(jobs):
                print(f"evaluated {index}/{len(jobs)}", flush=True)
    rows.sort(key=lambda row: row["task"])
    improvements = sorted(
        (row for row in rows if row["estimated_gain"] > 0),
        key=lambda row: (-row["estimated_gain"], row["task"]),
    )
    report = {
        "onnxruntime": ort.__version__,
        "baseline": args.baseline,
        "candidate": args.candidate,
        "estimated_total_gain": sum(max(0.0, row["estimated_gain"]) for row in rows),
        "improvement_count": len(improvements),
        "improvements": improvements,
        "rows": rows,
    }
    (ROOT / args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(f"improvements={len(improvements)} estimated_gain={report['estimated_total_gain']:.5f}")
    for row in improvements[:50]:
        base, cand = row["baseline"], row["candidate"]
        print(
            f"task{row['task']:03d} {row['estimated_gain']:+.4f}: "
            f"base {base['correct']}/{row['examples']} cost={base['cost']} -> "
            f"cand {cand['correct']}/{row['examples']} cost={cand['cost']}"
        )


if __name__ == "__main__":
    main()
