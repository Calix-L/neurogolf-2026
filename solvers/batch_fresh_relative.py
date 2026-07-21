#!/usr/bin/env python3
"""Run chunked official-generator relative audits for multiple task models."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import multiprocessing as mp
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[1]
ARC_GEN = ROOT / "external" / "ARC-GEN"
ID_MAP = ROOT / "external" / "google-code-golf-2025" / "data" / "id_map.csv"
sys.path.insert(0, str(ARC_GEN))


def encode(grid: list[list[int]]) -> np.ndarray:
    out = np.zeros((1, 10, 30, 30), dtype=np.float32)
    for row, values in enumerate(grid):
        for col, color in enumerate(values):
            out[0, color, row, col] = 1.0
    return out


def session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def run_chunk(job: tuple[int, str, str, str, int, int]) -> dict:
    task, generator_id, baseline_path, candidate_path, samples, seed = job
    generator = importlib.import_module(f"tasks.task_{generator_id}")
    baseline = session(Path(baseline_path))
    candidate = session(Path(candidate_path))
    random.seed(seed)
    stats = {
        "task": task,
        "generator": generator_id,
        "samples": samples,
        "seed": seed,
        "baseline_wrong": 0,
        "candidate_wrong": 0,
        "baseline_errors": 0,
        "candidate_errors": 0,
        "generation_errors": 0,
        "disagreements": 0,
        "candidate_only_regressions": 0,
        "candidate_fixes": 0,
    }
    completed = 0
    attempts = 0
    while completed < samples:
        attempts += 1
        if attempts > samples * 20:
            raise RuntimeError(f"generator {generator_id} failed too frequently")
        try:
            example = generator.generate()
        except Exception:
            stats["generation_errors"] += 1
            continue
        completed += 1
        inp = encode(example["input"])
        truth = encode(example["output"]) > 0
        try:
            base_out = baseline.run(["output"], {"input": inp})[0] > 0
        except Exception:
            stats["baseline_errors"] += 1
            continue
        try:
            candidate_out = candidate.run(["output"], {"input": inp})[0] > 0
        except Exception:
            stats["candidate_errors"] += 1
            continue
        base_wrong = not np.array_equal(base_out, truth)
        candidate_wrong = not np.array_equal(candidate_out, truth)
        stats["baseline_wrong"] += int(base_wrong)
        stats["candidate_wrong"] += int(candidate_wrong)
        stats["disagreements"] += int(not np.array_equal(base_out, candidate_out))
        stats["candidate_only_regressions"] += int(candidate_wrong and not base_wrong)
        stats["candidate_fixes"] += int(base_wrong and not candidate_wrong)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--tasks", nargs="+", required=True, type=int)
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--chunks", type=int, default=4)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=2026071400)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    with ID_MAP.open(newline="") as stream:
        generator_ids = {
            int(row["task_id"][4:]): row["original_id"] for row in csv.DictReader(stream)
        }

    jobs = []
    for task in args.tasks:
        baseline = (args.baseline / f"task{task:03d}.onnx").resolve()
        candidate = (args.candidate / f"task{task:03d}.onnx").resolve()
        if not baseline.is_file() or not candidate.is_file():
            raise SystemExit(f"missing model for task{task:03d}: {baseline} / {candidate}")
        quotient, remainder = divmod(args.samples, args.chunks)
        for chunk in range(args.chunks):
            count = quotient + int(chunk < remainder)
            seed = args.seed + task * 100 + chunk
            jobs.append((task, generator_ids[task], str(baseline), str(candidate), count, seed))

    by_task: dict[int, dict] = defaultdict(dict)
    numeric_keys = (
        "samples", "baseline_wrong", "candidate_wrong", "baseline_errors",
        "candidate_errors", "generation_errors", "disagreements",
        "candidate_only_regressions", "candidate_fixes",
    )
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for index, row in enumerate(pool.imap_unordered(run_chunk, jobs), 1):
            merged = by_task[row["task"]]
            merged.setdefault("task", row["task"])
            merged.setdefault("generator", row["generator"])
            merged.setdefault("seeds", []).append(row["seed"])
            for key in numeric_keys:
                merged[key] = merged.get(key, 0) + row[key]
            print(f"fresh chunks: {index}/{len(jobs)}", flush=True)

    results = []
    for task in sorted(by_task):
        row = by_task[task]
        row["passed_relative"] = (
            row["disagreements"] == 0
            and row["candidate_errors"] == 0
            and row["baseline_errors"] == 0
        )
        results.append(row)
    report = {
        "baseline": str(args.baseline),
        "candidate": str(args.candidate),
        "samples_per_task": args.samples,
        "workers": args.workers,
        "results": results,
        "all_passed_relative": all(row["passed_relative"] for row in results),
    }
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
