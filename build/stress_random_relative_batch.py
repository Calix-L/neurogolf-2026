#!/usr/bin/env python3
"""Compare two task directories on randomized valid-size one-hot ARC tensors."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from local_scorer import _sanitize


def session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    model = _sanitize(onnx.load(str(path)))
    if model is None:
        raise RuntimeError(f"sanitize failed: {path}")
    return ort.InferenceSession(
        model.SerializeToString(), sess_options=options, providers=["CPUExecutionProvider"]
    )


def one_hot(rng: np.random.Generator) -> np.ndarray:
    height = int(rng.integers(1, 31))
    width = int(rng.integers(1, 31))
    colors = rng.integers(0, 10, size=(height, width))
    tensor = np.zeros((1, 10, 30, 30), dtype=np.float32)
    rows, cols = np.indices((height, width))
    tensor[0, colors, rows, cols] = 1.0
    return tensor


def compare_task(job: tuple[int, Path, Path, int, int]) -> dict:
    task, baseline_path, candidate_path, seed, samples = job
    baseline = session(baseline_path)
    candidate = session(candidate_path)
    rng = np.random.default_rng(seed)
    disagreements = 0
    baseline_errors = 0
    candidate_errors = 0
    first = None
    corpus_hash = hashlib.sha256()
    for index in range(samples):
        tensor = one_hot(rng)
        corpus_hash.update(tensor.tobytes())
        try:
            expected = baseline.run(["output"], {"input": tensor})[0]
        except Exception as exc:
            baseline_errors += 1
            expected = None
            baseline_error = type(exc).__name__
        else:
            baseline_error = None
        try:
            actual = candidate.run(["output"], {"input": tensor})[0]
        except Exception as exc:
            candidate_errors += 1
            actual = None
            candidate_error = type(exc).__name__
        else:
            candidate_error = None
        same = baseline_error == candidate_error
        if same and expected is not None and actual is not None:
            same = np.array_equal(expected, actual)
        if not same:
            disagreements += 1
            if first is None:
                first = {
                    "index": index,
                    "baseline_error": baseline_error,
                    "candidate_error": candidate_error,
                }
    return {
        "task": task,
        "samples": samples,
        "seed": seed,
        "baseline_errors": baseline_errors,
        "candidate_errors": candidate_errors,
        "disagreements": disagreements,
        "first_disagreement": first,
        "corpus_sha256": corpus_hash.hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--tasks", required=True, help="Comma-separated task ids")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    tasks = [int(value) for value in args.tasks.split(",") if value.strip()]
    jobs = [
        (
            task,
            args.baseline / f"task{task:03d}.onnx",
            args.candidate / f"task{task:03d}.onnx",
            args.seed + task,
            args.samples,
        )
        for task in tasks
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(compare_task, jobs))
    result = {
        "baseline": str(args.baseline),
        "candidate": str(args.candidate),
        "task_count": len(tasks),
        "samples_per_task": args.samples,
        "total_samples": sum(row["samples"] for row in rows),
        "total_baseline_errors": sum(row["baseline_errors"] for row in rows),
        "total_candidate_errors": sum(row["candidate_errors"] for row in rows),
        "total_disagreements": sum(row["disagreements"] for row in rows),
        "tasks": rows,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in result if key != "tasks"}))


if __name__ == "__main__":
    main()
