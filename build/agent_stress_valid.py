#!/usr/bin/env python3
"""ARC-GEN truth stress that skips generator outputs outside the 30x30 contract."""

from __future__ import annotations

import argparse
import importlib
import multiprocessing as mp
import random
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from local_scorer import _sanitize


ROOT = Path(__file__).resolve().parent


def encode(grid):
    if not grid or not grid[0] or len(grid) > 30 or max(map(len, grid)) > 30:
        return None
    out = np.zeros((1, 10, 30, 30), np.float32)
    for row, values in enumerate(grid):
        for col, color in enumerate(values):
            if not 0 <= color < 10:
                return None
            out[0, color, row, col] = 1
    return out


def session(path):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(
        _sanitize(onnx.load(path)).SerializeToString(), options,
        providers=["CPUExecutionProvider"])


def worker(job):
    module_name, candidate_path, seed, wanted, stop_on_failure = job
    sys.path.insert(0, str(ROOT / "external/ARC-GEN"))
    generator = importlib.import_module(f"tasks.task_{module_name}")
    candidate = session(candidate_path)
    random.seed(seed)
    result = {"valid": 0, "attempts": 0, "generator_errors": 0,
              "ineligible": 0, "wrong": 0, "runtime_errors": 0,
              "first_failure": None}
    max_attempts = max(1000, wanted * 20)
    while result["valid"] < wanted and result["attempts"] < max_attempts:
        result["attempts"] += 1
        try:
            example = generator.generate()
        except Exception:
            result["generator_errors"] += 1
            continue
        encoded = encode(example.get("input"))
        truth = encode(example.get("output"))
        if encoded is None or truth is None:
            result["ineligible"] += 1
            continue
        result["valid"] += 1
        try:
            actual = candidate.run(["output"], {"input": encoded})[0] > 0
            if not np.array_equal(actual, truth > 0):
                result["wrong"] += 1
                if result["first_failure"] is None:
                    result["first_failure"] = {
                        "seed": seed,
                        "valid_offset": result["valid"] - 1,
                        "different_cells": int(np.count_nonzero(actual != (truth > 0))),
                    }
                if stop_on_failure:
                    break
        except Exception as exc:  # ORT failure is a candidate failure.
            result["runtime_errors"] += 1
            if result["first_failure"] is None:
                result["first_failure"] = {
                    "seed": seed,
                    "valid_offset": result["valid"] - 1,
                    "error": type(exc).__name__,
                }
            if stop_on_failure:
                break
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generator", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261712)
    parser.add_argument("--stop-on-failure", action="store_true")
    args = parser.parse_args()
    sizes = [args.samples // args.workers] * args.workers
    for index in range(args.samples % args.workers):
        sizes[index] += 1
    jobs = [(args.generator, args.candidate, args.seed + index, count,
             args.stop_on_failure) for index, count in enumerate(sizes)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(worker, jobs)
    totals = {key: sum(row[key] for row in rows) for key in
              ("valid", "attempts", "generator_errors", "ineligible", "wrong",
               "runtime_errors")}
    totals["first_failures"] = [row["first_failure"] for row in rows
                                if row["first_failure"] is not None]
    print(totals)


if __name__ == "__main__":
    main()
