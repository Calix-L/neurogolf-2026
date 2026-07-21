"""Audit local NeuroGolf candidates against the current verified baseline.

The script discovers taskNNN.onnx files, deduplicates them by content hash,
filters candidates with a cheap static cost estimate, verifies every public
example, and finally scores survivors with the local official-style scorer.

Run this with the ORT version used by Kaggle, for example::

    .venv-ort124/bin/python audit_candidates.py --workers 8
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import signal
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import onnx
import onnxruntime as ort

from local_scorer import _sanitize, score_onnx
from solvers.opt_common import fast_cost


ROOT = Path(__file__).resolve().parent
# Historical solver experiments often use names such as
# ``task018_retry.onnx``.  The task id is still unambiguous, so include those
# artifacts in discovery while retaining the exact-name baseline convention.
TASK_RE = re.compile(r"^task(\d{3})(?:[^0-9].*)?\.onnx$")
DEFAULT_SCAN_ROOTS = ("bundles", "datasets", "solvers", "solvers_1x1", "solvers_sgd", "solvers_sgd2")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def task_number(path: Path) -> int | None:
    match = TASK_RE.match(path.name)
    if not match:
        return None
    task = int(match.group(1))
    return task if 1 <= task <= 400 else None


def discover(scan_roots: Iterable[str], baseline_dir: Path) -> dict[int, dict[str, dict]]:
    candidates: dict[int, dict[str, dict]] = defaultdict(dict)
    baseline_dir = baseline_dir.resolve()
    for root_name in scan_roots:
        scan_root = (ROOT / root_name).resolve()
        if not scan_root.exists():
            continue
        for path in scan_root.rglob("task*.onnx"):
            if not path.is_file() or baseline_dir in path.parents:
                continue
            task = task_number(path)
            if task is None:
                continue
            digest = sha256_file(path)
            rel = str(path.relative_to(ROOT)) if ROOT in path.parents else str(path)
            item = candidates[task].setdefault(digest, {"path": rel, "aliases": []})
            if rel != item["path"] and len(item["aliases"]) < 20:
                item["aliases"].append(rel)
    return candidates


def encode(grid: list[list[int]]) -> np.ndarray:
    out = np.zeros((1, 10, 30, 30), dtype=np.float32)
    for row, values in enumerate(grid[:30]):
        for col, color in enumerate(values[:30]):
            if 0 <= color < 10:
                out[0, color, row, col] = 1.0
    return out


def load_examples(task: int) -> list[tuple[np.ndarray, np.ndarray]]:
    with (ROOT / "input" / f"task{task:03d}.json").open() as f:
        raw = json.load(f)
    examples = []
    for split in ("train", "test", "arc-gen"):
        for example in raw.get(split, []):
            inp, expected = example["input"], example["output"]
            if not inp or not expected:
                continue
            if max(len(inp), len(inp[0]), len(expected), len(expected[0])) > 30:
                continue
            examples.append((encode(inp), encode(expected)))
    return examples


def verify_and_score(job: tuple[int, str, str, int]) -> dict:
    task, digest, rel_path, timeout = job
    path = ROOT / rel_path
    result = {
        "task": task,
        "sha256": digest,
        "path": rel_path,
        "status": "unknown",
        "examples": 0,
    }
    try:
        if timeout:
            signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError()))
            signal.alarm(timeout)
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        # Kaggle sanitizes tensor/node names before creating the runtime
        # session. Some accepted public artifacts (notably task148) contain
        # duplicate raw node names and only load after this normalization.
        sanitized = _sanitize(onnx.load(str(path)))
        if sanitized is None:
            result["status"] = "sanitize_failed"
            return result
        session = ort.InferenceSession(sanitized.SerializeToString(), sess_options=options,
                                       providers=["CPUExecutionProvider"])
        examples = load_examples(task)
        for inp, expected in examples:
            output = session.run(["output"], {"input": inp})[0]
            result["examples"] += 1
            if not np.array_equal((output > 0.0).astype(np.float32), expected):
                result["status"] = "functional_mismatch"
                return result
        if not examples:
            result["status"] = "no_examples"
            return result
        scored = score_onnx(str(path), examples[0][0])
        result.update(scored)
        return result
    except Exception as exc:  # Keep a bad public artifact from stopping the audit.
        result["status"] = f"error:{type(exc).__name__}"
        result["error"] = str(exc)[:300]
        return result
    finally:
        if timeout:
            signal.alarm(0)


def static_cost(path: Path) -> int | None:
    try:
        return int(fast_cost(path.read_bytes()))
    except Exception:
        return None


def max_einsum_inputs(path: Path) -> int | None:
    try:
        model = onnx.load(path, load_external_data=False)
        return max((len(node.input) for node in model.graph.node if node.op_type == "Einsum"), default=0)
    except Exception:
        return None


def load_result_cache(path: Path) -> dict[tuple[int, str], dict]:
    cache = {}
    if not path.exists():
        return cache
    with path.open() as stream:
        for line in stream:
            try:
                row = json.loads(line)
                cache[(int(row["task"]), row["sha256"])] = row
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
    return cache


def map_with_progress(pool, jobs: list[tuple[int, str, str, int]], label: str,
                      cache: dict[tuple[int, str], dict], cache_path: Path) -> list[dict]:
    """Run expensive audits unordered and expose progress while they execute."""
    total = len(jobs)
    results, pending = [], []
    for job in jobs:
        task, digest, rel_path, _ = job
        cached = cache.get((task, digest))
        if cached is None:
            pending.append(job)
        else:
            cached = dict(cached)
            cached["path"] = rel_path
            results.append(cached)
    if results:
        print(f"{label}: reused {len(results)}/{total} result-cache rows", flush=True)
    done = len(results)
    for result in pool.imap_unordered(verify_and_score, pending, chunksize=1):
        results.append(result)
        cache[(result["task"], result["sha256"])] = result
        with cache_path.open("a") as stream:
            stream.write(json.dumps(result, separators=(",", ":")) + "\n")
        done += 1
        if done == total or done % 25 == 0:
            print(f"{label}: {done}/{total}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="tmp_restore")
    parser.add_argument("--scan-root", action="append", dest="scan_roots")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--job-timeout", type=int, default=0,
                        help="Best-effort Python alarm; native ORT kernels may not be interrupted")
    parser.add_argument("--max-einsum-inputs", type=int, default=0,
                        help="Skip contraction-heavy models above this input count; 0 disables it")
    parser.add_argument("--skip-path", action="append", default=[],
                        help="Skip a known pathological candidate path relative to the workspace")
    parser.add_argument("--static-ratio", type=float, default=1.10,
                        help="Keep candidates whose static cost is <= baseline * ratio")
    parser.add_argument("--output-prefix", default="candidate_audit_ort124")
    parser.add_argument("--index-only", action="store_true")
    parser.add_argument("--changed-baseline-only", action="store_true",
                        help="Score baseline tasks only where a filtered candidate exists")
    parser.add_argument("--baseline-report",
                        help="Reuse baseline_results from an existing full audit JSON")
    parser.add_argument("--result-cache", default="audit_result_cache_ort124.jsonl",
                        help="Append-only per-model result cache for resumable audits")
    args = parser.parse_args()

    baseline_dir = (ROOT / args.baseline).resolve()
    baseline_paths = {task: baseline_dir / f"task{task:03d}.onnx" for task in range(1, 401)}
    missing = [task for task, path in baseline_paths.items() if not path.is_file()]
    if missing:
        raise SystemExit(f"baseline is missing {len(missing)} tasks: {missing[:10]}")

    scan_roots = args.scan_roots or list(DEFAULT_SCAN_ROOTS)
    print(f"ORT={ort.__version__}; baseline={baseline_dir}; roots={scan_roots}", flush=True)
    candidates = discover(scan_roots, baseline_dir)
    unique_count = sum(len(items) for items in candidates.values())
    print(f"discovered {unique_count} unique task candidates", flush=True)

    baseline_meta = {}
    jobs = []
    for task, base_path in baseline_paths.items():
        base_hash = sha256_file(base_path)
        base_static = static_cost(base_path)
        baseline_meta[task] = {"path": str(base_path.relative_to(ROOT)), "sha256": base_hash,
                               "static_cost": base_static}
        for digest, item in candidates.get(task, {}).items():
            if digest == base_hash:
                continue
            item_path = ROOT / item["path"]
            if item["path"] in args.skip_path:
                continue
            candidate_static = static_cost(item_path)
            item["static_cost"] = candidate_static
            if candidate_static is None or base_static is None:
                continue
            if args.max_einsum_inputs:
                einsum_inputs = max_einsum_inputs(item_path)
                if einsum_inputs is None or einsum_inputs > args.max_einsum_inputs:
                    continue
            if candidate_static <= base_static * args.static_ratio:
                jobs.append((task, digest, item["path"], args.job_timeout))

    index_path = ROOT / f"{args.output_prefix}_index.json"
    index_path.write_text(json.dumps({
        "onnxruntime": ort.__version__,
        "baseline": baseline_meta,
        "candidates": candidates,
        "jobs": len(jobs),
    }, indent=2))
    print(f"kept {len(jobs)} candidates after static filter; wrote {index_path.name}", flush=True)
    if args.index_only:
        return

    changed_tasks = {task for task, _, _, _ in jobs}
    baseline_jobs = [
        (task, meta["sha256"], meta["path"], args.job_timeout)
        for task, meta in baseline_meta.items()
        if not args.changed_baseline_only or task in changed_tasks
    ]
    cached_baseline = None
    if args.baseline_report:
        with (ROOT / args.baseline_report).open() as f:
            cached_baseline = {}
            for row in json.load(f).get("baseline_results", []):
                task = row["task"]
                if task in baseline_meta and row.get("sha256") == baseline_meta[task]["sha256"]:
                    cached_baseline[task] = row
        missing_cached = sorted(task for task in changed_tasks if task not in cached_baseline)
        baseline_jobs = [
            (task, baseline_meta[task]["sha256"], baseline_meta[task]["path"], args.job_timeout)
            for task in missing_cached
        ]

    ctx = mp.get_context("spawn")
    result_cache_path = ROOT / args.result_cache
    result_cache = load_result_cache(result_cache_path)
    with ctx.Pool(max(1, args.workers), maxtasksperchild=20) as pool:
        if cached_baseline is None:
            print(f"scoring {len(baseline_jobs)} baseline tasks...", flush=True)
            baseline_results = map_with_progress(
                pool, baseline_jobs, "baseline", result_cache, result_cache_path
            )
        else:
            baseline_results = [cached_baseline[task] for task in sorted(changed_tasks)
                                if task in cached_baseline]
            print(f"reused {len(baseline_results)} baseline tasks from {args.baseline_report}", flush=True)
            if baseline_jobs:
                print(f"scoring {len(baseline_jobs)} uncached baseline tasks...", flush=True)
                baseline_results.extend(map_with_progress(
                    pool, baseline_jobs, "baseline", result_cache, result_cache_path
                ))
        print(f"auditing {len(jobs)} filtered candidates...", flush=True)
        candidate_results = map_with_progress(
            pool, jobs, "candidates", result_cache, result_cache_path
        )

    baseline_by_task = {row["task"]: row for row in baseline_results}
    improvements = []
    for row in candidate_results:
        baseline = baseline_by_task[row["task"]]
        if row.get("status") != "ok" or baseline.get("status") != "ok":
            continue
        if row["cost"] >= baseline["cost"]:
            continue
        row = dict(row)
        row["baseline_cost"] = baseline["cost"]
        row["baseline_points"] = baseline["points"]
        row["gain"] = row["points"] - baseline["points"]
        row["aliases"] = candidates[row["task"]][row["sha256"]]["aliases"]
        improvements.append(row)
    improvements.sort(key=lambda row: (-row["gain"], row["task"]))

    report = {
        "onnxruntime": ort.__version__,
        "baseline_scope": "changed_tasks" if args.changed_baseline_only else "all_tasks",
        "baseline_task_count": len(baseline_results),
        "baseline_total": sum(row.get("points", 0.0) for row in baseline_results),
        "baseline_results": sorted(baseline_results, key=lambda row: row["task"]),
        "baseline_high_cost": sorted(
            (row for row in baseline_results if row.get("status") == "ok"),
            key=lambda row: (-row["cost"], row["task"]),
        )[:40],
        "baseline_bad": [row for row in baseline_results if row.get("status") != "ok"],
        "candidate_count": len(candidate_results),
        "candidate_status_counts": dict(sorted({
            status: sum(row.get("status") == status for row in candidate_results)
            for status in {row.get("status") for row in candidate_results}
        }.items())),
        "improvement_count": len(improvements),
        "total_independent_gain": sum(row["gain"] for row in improvements),
        "improvements": improvements,
    }
    report_path = ROOT / f"{args.output_prefix}.json"
    report_path.write_text(json.dumps(report, indent=2))

    csv_path = ROOT / f"{args.output_prefix}_improvements.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=(
            "task", "gain", "baseline_cost", "cost", "points", "examples", "path", "sha256"
        ))
        writer.writeheader()
        for row in improvements:
            writer.writerow({key: row.get(key) for key in writer.fieldnames})

    print(f"baseline total={report['baseline_total']:.5f}; bad={len(report['baseline_bad'])}")
    print(f"verified improvements={len(improvements)}; independent gain={report['total_independent_gain']:.5f}")
    for row in improvements[:40]:
        print(f"task{row['task']:03d} +{row['gain']:.5f}: {row['baseline_cost']} -> {row['cost']} {row['path']}")
    print(f"wrote {report_path.name} and {csv_path.name}")


if __name__ == "__main__":
    main()
