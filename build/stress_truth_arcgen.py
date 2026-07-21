#!/usr/bin/env python3
"""Measure candidate and baseline accuracy against fresh ARC-GEN truth."""

import argparse
import concurrent.futures
import gzip
import importlib
import json
import multiprocessing as mp
import os
import random
import signal
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from local_scorer import _sanitize

ROOT = Path(__file__).resolve().parent


class GeneratorDrawTimeout(Exception):
    """Raised when one ARC-GEN draw gets stuck in an internal rejection loop."""


def _draw_timeout(_signum, _frame):
    raise GeneratorDrawTimeout()


def encode(grid):
    out = np.zeros((1, 10, 30, 30), np.float32)
    for r, row in enumerate(grid):
        for c, color in enumerate(row):
            out[0, color, r, c] = 1
    return out


def session(path):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    return ort.InferenceSession(_sanitize(onnx.load(path)).SerializeToString(), opts,
                                providers=["CPUExecutionProvider"])


def worker(job):
    module_name, baseline_path, candidate_path, seed, count, stop_on_failure, candidate_only = job
    sys.path.insert(0, str(ROOT / "external" / "ARC-GEN"))
    generator = importlib.import_module(f"tasks.task_{module_name}")
    baseline = None if candidate_only else session(baseline_path)
    candidate = session(candidate_path)
    random.seed(seed)
    result = {"samples": 0, "baseline_wrong": 0, "candidate_wrong": 0,
              "baseline_errors": 0, "candidate_errors": 0,
              "disagreements": 0, "candidate_first": None,
              "disagreement_first": None}
    attempts = 0
    # A few ARC-GEN generators contain unbounded rejection loops for rare RNG
    # states.  Time-box each draw independently so one bad seed cannot stall an
    # otherwise parallel 10k gate.  Only successfully generated, shape-valid
    # examples count toward ``result["samples"]``.
    draw_timeout = float(os.environ.get("ARCGEN_DRAW_TIMEOUT", "2.0"))
    old_handler = signal.signal(signal.SIGALRM, _draw_timeout)
    while result["samples"] < count:
        attempts += 1
        if attempts > max(1000, count * 2):
            raise RuntimeError("too many invalid ARC-GEN draws")
        try:
            signal.setitimer(signal.ITIMER_REAL, draw_timeout)
            example = generator.generate()
        except (IndexError, TypeError, ValueError, ZeroDivisionError,
                GeneratorDrawTimeout):
            continue
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        grids = (example.get("input"), example.get("output"))
        if any(
            not grid or not grid[0] or len(grid) > 30 or len(grid[0]) > 30
            for grid in grids
        ):
            continue
        x, truth = encode(grids[0]), encode(grids[1]).astype(bool)
        offset = result["samples"]
        result["samples"] += 1
        a = None
        if baseline is not None:
            try:
                a = baseline.run(["output"], {"input": x})[0] > 0
                result["baseline_wrong"] += not np.array_equal(a, truth)
            except Exception:
                result["baseline_errors"] += 1
        try:
            b = candidate.run(["output"], {"input": x})[0] > 0
            if a is not None and not np.array_equal(a, b):
                result["disagreements"] += 1
                if result["disagreement_first"] is None:
                    result["disagreement_first"] = {
                        "seed": seed,
                        "offset": offset,
                        "different_cells": int(np.count_nonzero(a != b)),
                    }
            wrong = not np.array_equal(b, truth)
            result["candidate_wrong"] += wrong
            if wrong and result["candidate_first"] is None:
                result["candidate_first"] = {"seed": seed, "offset": offset,
                                             "different_cells": int(np.count_nonzero(b != truth))}
            if wrong and stop_on_failure:
                break
        except Exception as exc:
            result["candidate_errors"] += 1
            if result["candidate_first"] is None:
                result["candidate_first"] = {"seed": seed, "offset": offset,
                                             "error": type(exc).__name__}
            if stop_on_failure:
                break
    signal.signal(signal.SIGALRM, old_handler)
    return result


def cached_worker(job):
    baseline_path, candidate_path, examples, stop_on_failure, candidate_only = job
    baseline = None if candidate_only else session(baseline_path)
    candidate = session(candidate_path)
    result = {"samples": 0, "baseline_wrong": 0, "candidate_wrong": 0,
              "baseline_errors": 0, "candidate_errors": 0,
              "disagreements": 0, "candidate_first": None,
              "disagreement_first": None}
    for offset, example in examples:
        x, truth = encode(example["input"]), encode(example["output"]).astype(bool)
        result["samples"] += 1
        a = None
        if baseline is not None:
            try:
                a = baseline.run(["output"], {"input": x})[0] > 0
                result["baseline_wrong"] += not np.array_equal(a, truth)
            except Exception:
                result["baseline_errors"] += 1
        try:
            b = candidate.run(["output"], {"input": x})[0] > 0
            if a is not None and not np.array_equal(a, b):
                result["disagreements"] += 1
                if result["disagreement_first"] is None:
                    result["disagreement_first"] = {
                        "seed": "cache", "offset": offset,
                        "different_cells": int(np.count_nonzero(a != b)),
                    }
            wrong = not np.array_equal(b, truth)
            result["candidate_wrong"] += wrong
            if wrong and result["candidate_first"] is None:
                result["candidate_first"] = {
                    "seed": "cache", "offset": offset,
                    "different_cells": int(np.count_nonzero(b != truth)),
                }
            if wrong and stop_on_failure:
                break
        except Exception as exc:
            result["candidate_errors"] += 1
            if result["candidate_first"] is None:
                result["candidate_first"] = {
                    "seed": "cache", "offset": offset, "error": type(exc).__name__
                }
            if stop_on_failure:
                break
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20260712)
    ap.add_argument("--stop-on-failure", action="store_true",
                    help="Stop each worker at its first candidate error or mismatch")
    ap.add_argument("--candidate-only", action="store_true",
                    help="Skip baseline inference for faster truth screening")
    ap.add_argument("--cache", type=Path,
                    help="Reuse a corpus produced by build_arcgen_cache.py")
    ap.add_argument(
        "--wall-timeout",
        type=float,
        default=float(os.environ.get("ARCGEN_WALL_TIMEOUT", "900")),
        help="Abort an uncached gate after this many seconds (default: 900)",
    )
    a = ap.parse_args()
    sizes = [a.samples // a.workers] * a.workers
    for i in range(a.samples % a.workers): sizes[i] += 1
    if a.cache:
        with gzip.open(a.cache, "rt", encoding="utf-8") as stream:
            examples = [(index, json.loads(line)) for index, line in enumerate(stream)
                        if line.strip()]
        if len(examples) < a.samples:
            raise SystemExit(f"cache has {len(examples)} examples, need {a.samples}")
        examples = examples[:a.samples]
        jobs, start = [], 0
        for size in sizes:
            jobs.append((a.baseline, a.candidate, examples[start:start + size],
                         a.stop_on_failure, a.candidate_only))
            start += size
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            rows = list(pool.map(cached_worker, jobs))
    else:
        jobs = [(a.generator, a.baseline, a.candidate, a.seed + i, n,
                 a.stop_on_failure, a.candidate_only) for i, n in enumerate(sizes)]
        with mp.get_context("spawn").Pool(a.workers) as pool:
            pending = pool.map_async(worker, jobs)
            try:
                rows = pending.get(timeout=a.wall_timeout)
            except mp.TimeoutError as exc:
                pool.terminate()
                raise SystemExit(
                    f"ARC-GEN gate exceeded {a.wall_timeout:g}s wall timeout"
                ) from exc
    print({key: sum(r[key] for r in rows) for key in
           ["samples", "baseline_wrong", "candidate_wrong", "baseline_errors",
            "candidate_errors", "disagreements"]})
    first = [r["candidate_first"] for r in rows if r["candidate_first"] is not None]
    print({"candidate_first_failures": first})
    disagreement_first = [
        r["disagreement_first"] for r in rows if r["disagreement_first"] is not None
    ]
    print({"candidate_first_disagreements": disagreement_first})


if __name__ == "__main__":
    main()
