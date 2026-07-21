#!/usr/bin/env python3
"""Fast single-task gate for high-gain NeuroGolf iterations.

The gate deliberately uses the same ORT version and official-style scorer as
the full audit, but avoids rescanning 400 tasks.  It checks every fixed example,
optionally checks fresh or cached ARC-GEN truth, reports the exact logarithmic
gain over the current baseline, and only updates the rolling ledger when
``--accept`` is supplied.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from local_scorer import _sanitize, score_onnx


ROOT = Path(__file__).resolve().parent
BASELINE_NAME = "v98"
BASELINE_DIR = ROOT / "tmp_v98"
LEDGER = ROOT / "rolling_after_v98.json"
LEDGER_LOCK = ROOT / ".rolling_gate.lock"
BASELINE_LOCAL_POINTS = 7376.844874692701
NEXT_SUBMIT_POINTS = BASELINE_LOCAL_POINTS + 2.0


def encode(grid: list[list[int]]) -> np.ndarray | None:
    if not grid or not grid[0] or max(len(grid), len(grid[0])) > 30:
        return None
    tensor = np.zeros((1, 10, 30, 30), dtype=np.float32)
    for row, values in enumerate(grid):
        for col, color in enumerate(values):
            tensor[0, color, row, col] = 1.0
    return tensor


def session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    model = _sanitize(onnx.load(path))
    if model is None:
        raise RuntimeError("model was rejected by sanitizer")
    return ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )


def fixed_examples(task: int) -> list[dict]:
    data = json.loads((ROOT / "input" / f"task{task:03d}.json").read_text())
    return [example for split in ("train", "test", "arc-gen") for example in data.get(split, [])]


def check_examples(sess: ort.InferenceSession, examples: list[dict]) -> tuple[int, int]:
    passed = 0
    eligible = 0
    for example in examples:
        encoded_input = encode(example["input"])
        expected = encode(example["output"])
        if encoded_input is None or expected is None:
            continue
        eligible += 1
        actual = sess.run(["output"], {"input": encoded_input})[0]
        if not np.array_equal(actual > 0, expected > 0):
            return passed, eligible
        passed += 1
    return passed, eligible


def generator_for(task: int):
    sys.path.insert(0, str(ROOT / "external" / "ARC-GEN"))
    import task_list  # pylint: disable=import-error,import-outside-toplevel

    task_id, (generator, _) = list(task_list.task_list().items())[task - 1]
    return task_id, generator


def stress(candidate: Path, task: int, count: int, seed: int,
           workers: int) -> tuple[str, int, int]:
    """Run the same candidate-only ARC-GEN screen in parallel."""
    from stress_truth_arcgen import cached_worker, worker  # pylint: disable=import-outside-toplevel

    task_id, _ = generator_for(task)
    workers = max(1, min(workers, count))
    sizes = [count // workers] * workers
    for index in range(count % workers):
        sizes[index] += 1
    cache = None
    for path in sorted((ROOT / "arcgen_cache").glob(f"{task_id}_*.jsonl.gz")):
        manifest_path = path.with_suffix(path.suffix + ".json")
        if not manifest_path.exists():
            continue
        if int(json.loads(manifest_path.read_text()).get("samples", 0)) >= count:
            cache = path
            break
    if cache is not None:
        with gzip.open(cache, "rt", encoding="utf-8") as stream:
            examples = [(index, json.loads(line)) for index, line in enumerate(stream)
                        if line.strip()][:count]
        jobs, start = [], 0
        for size in sizes:
            # The gate requires zero failures.  Once a shard finds one, the
            # remaining examples in that shard cannot change the decision.
            jobs.append(("", str(candidate), examples[start:start + size], True, True))
            start += size
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(cached_worker, jobs))
    else:
        jobs = [
            # Candidate-only truth screening is a zero-error gate, so stop a
            # worker at its first mismatch/runtime error.
            (task_id, "", str(candidate), seed + index, size, True, True)
            for index, size in enumerate(sizes)
        ]
        with mp.get_context("spawn").Pool(workers) as pool:
            rows = pool.map(worker, jobs)
    samples = sum(row["samples"] for row in rows)
    failures = sum(row["candidate_wrong"] + row["candidate_errors"] for row in rows)
    return task_id, samples - failures, samples


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_ledger() -> dict:
    if LEDGER.exists():
        return json.loads(LEDGER.read_text())
    return {
        "baseline": BASELINE_NAME,
        "baseline_local_points": BASELINE_LOCAL_POINTS,
        "submit_threshold_gain": 2.0,
        "accepted": {},
    }


def ledger_gain(ledger: dict) -> float:
    return sum(float(item["gain"]) for item in ledger["accepted"].values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", type=int)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--stress", type=int, default=0)
    parser.add_argument("--stress-workers", type=int,
                        default=min(16, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--accept", action="store_true")
    args = parser.parse_args()

    task = args.task
    candidate = args.candidate.resolve()
    baseline = BASELINE_DIR / f"task{task:03d}.onnx"
    if not candidate.is_file() or not baseline.is_file():
        raise SystemExit(f"candidate or extracted {BASELINE_NAME} baseline is missing")

    examples = fixed_examples(task)
    probe = next(encoded for example in examples if (encoded := encode(example["input"])) is not None)
    base_score = score_onnx(str(baseline), probe)
    cand_score = score_onnx(str(candidate), probe)
    if base_score["status"] != "ok" or cand_score["status"] != "ok":
        raise SystemExit({"baseline": base_score, "candidate": cand_score})

    gain = math.log(base_score["cost"] / cand_score["cost"])
    # Cost is the cheapest and most selective gate.  Structural searches often
    # emit many functionally plausible models whose tensor memory makes them
    # more expensive than the baseline; do not spend a full fixed-set pass on
    # candidates that cannot improve the score.
    fixed_passed, fixed_total = (0, len(examples))
    if gain > 0:
        sess = session(candidate)
        fixed_passed, fixed_total = check_examples(sess, examples)
    task_id, stress_passed, stress_total = ("", 0, 0)
    if args.stress and fixed_passed == fixed_total and gain > 0:
        task_id, stress_passed, stress_total = stress(
            candidate, task, args.stress, args.seed, args.stress_workers
        )

    accepted = (
        fixed_passed == fixed_total
        and gain > 0
        and (not args.stress or stress_passed == stress_total)
    )
    ledger = load_ledger()
    if args.accept:
        relative_parts = candidate.relative_to(ROOT).parts
        external_candidate = bool(relative_parts and relative_parts[0] in {"bundles", "datasets", "kernels"})
        if external_candidate and gain >= 0.10 and not args.stress:
            raise SystemExit(
                "refusing unstressed external candidate with gain >= 0.10; "
                "rerun with --stress 1000 or more"
            )
        if not accepted:
            raise SystemExit("refusing --accept because a correctness or gain gate failed")
        # Multiple independent task gates may finish together.  Serialize only
        # the tiny read-modify-write section so parallel validation cannot lose
        # an already accepted task.
        with LEDGER_LOCK.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            ledger = load_ledger()
            ledger["accepted"][f"task{task:03d}"] = {
                "path": str(candidate.relative_to(ROOT)),
                "sha256": digest(candidate),
                "baseline_cost": base_score["cost"],
                "candidate_cost": cand_score["cost"],
                "gain": gain,
                "fixed_examples": fixed_total,
                "arcgen_task": task_id,
                "stress_examples": stress_total,
                "stress_seed": args.seed if args.stress else None,
            }
            ledger["cumulative_gain"] = ledger_gain(ledger)
            ledger["projected_local_points"] = BASELINE_LOCAL_POINTS + ledger["cumulative_gain"]
            ledger["ready_to_submit"] = ledger["projected_local_points"] >= NEXT_SUBMIT_POINTS
            temporary = LEDGER.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(ledger, indent=2) + "\n")
            temporary.replace(LEDGER)
            fcntl.flock(lock, fcntl.LOCK_UN)

    cumulative = ledger_gain(ledger)
    result = {
        "task": task,
        "candidate": str(candidate),
        "baseline_cost": base_score["cost"],
        "candidate_cost": cand_score["cost"],
        "gain": gain,
        "fixed": f"{fixed_passed}/{fixed_total}",
        "arcgen_task": task_id or None,
        "stress": f"{stress_passed}/{stress_total}" if args.stress else None,
        "gate_passed": accepted,
        "ledger_updated": bool(args.accept and accepted),
        "ledger_cumulative_gain": cumulative,
        "remaining_to_submit": max(0.0, 2.0 - cumulative),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
