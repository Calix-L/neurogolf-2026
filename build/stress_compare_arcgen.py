#!/usr/bin/env python3
"""Compare two ONNX models on fresh deterministic ARC-GEN samples."""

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
    out = np.zeros((1, 10, 30, 30), np.float32)
    for r, row in enumerate(grid):
        for c, color in enumerate(row):
            out[0, color, r, c] = 1
    return out


def worker(job):
    module_name, baseline_path, candidate_path, seed, count = job
    sys.path.insert(0, str(ROOT / "external" / "ARC-GEN"))
    generator = importlib.import_module(f"tasks.task_{module_name}")
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    baseline = ort.InferenceSession(
        _sanitize(onnx.load(baseline_path)).SerializeToString(), opts,
        providers=["CPUExecutionProvider"])
    candidate = ort.InferenceSession(
        _sanitize(onnx.load(candidate_path)).SerializeToString(), opts,
        providers=["CPUExecutionProvider"])
    random.seed(seed)
    checked = skipped = 0
    for offset in range(count):
        example = generator.generate()
        grid = example["input"]
        if not grid or len(grid) > 30 or len(grid[0]) > 30:
            skipped += 1
            continue
        x = encode(grid)
        try:
            a = baseline.run(["output"], {"input": x})[0] > 0
        except Exception:
            skipped += 1
            continue
        try:
            b = candidate.run(["output"], {"input": x})[0] > 0
        except Exception as exc:
            return {"seed": seed, "offset": offset, "candidate_error": type(exc).__name__}
        checked += 1
        if not np.array_equal(a, b):
            return {"seed": seed, "offset": offset, "different_cells": int(np.count_nonzero(a != b))}
    return {"checked": checked, "skipped": skipped}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", required=True, help="ARC task hash, e.g. 0e206a2e")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--samples", type=int, default=100000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20260711)
    args = ap.parse_args()
    sizes = [args.samples // args.workers] * args.workers
    for i in range(args.samples % args.workers):
        sizes[i] += 1
    jobs = [
        (args.generator, args.baseline, args.candidate, args.seed + i, size)
        for i, size in enumerate(sizes)
    ]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        results = pool.map(worker, jobs)
    differences = [x for x in results if "seed" in x]
    print({"samples": args.samples, "workers": args.workers,
           "checked": sum(x.get("checked", 0) for x in results),
           "skipped_baseline_errors": sum(x.get("skipped", 0) for x in results),
           "differences": differences})


if __name__ == "__main__":
    main()
