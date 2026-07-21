#!/usr/bin/env python3
"""Rank task158 ONNX candidates by fractional expected NeuroGolf points."""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from local_scorer import _encode, _sanitize, score_onnx


def make_session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    model = _sanitize(onnx.load(path))
    if model is None:
        raise ValueError("sanitize failed")
    return ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )


def evaluate(job: tuple[Path, list[tuple[np.ndarray, np.ndarray]]]) -> dict:
    path, examples = job
    row = {"path": str(path)}
    try:
        score = score_onnx(path, examples[0][0])
        row.update({key: score.get(key) for key in ("status", "params", "memory", "cost", "points")})
        if score.get("status") != "ok":
            return row
        session = make_session(path)
        wrong = errors = 0
        for x, truth in examples:
            try:
                prediction = session.run(["output"], {"input": x})[0] > 0
                wrong += not np.array_equal(prediction, truth)
            except Exception:
                errors += 1
        samples = len(examples)
        accuracy = (samples - wrong - errors) / samples
        row.update(
            samples=samples,
            wrong=wrong,
            errors=errors,
            accuracy=accuracy,
            expected_points=float(score["points"]) * accuracy,
        )
    except Exception as exc:
        row.update(status=f"ERROR:{type(exc).__name__}", error=str(exc))
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--baseline", type=Path, default=Path("tmp_v222_pool/task158.onnx"))
    parser.add_argument("--output", type=Path, default=Path("fractional_task158_results.json"))
    args = parser.parse_args()

    examples: list[tuple[np.ndarray, np.ndarray]] = []
    with gzip.open(args.cache, "rt", encoding="utf-8") as stream:
        for line in stream:
            if len(examples) >= args.samples:
                break
            item = json.loads(line)
            examples.append((_encode(item["input"]), _encode(item["output"]).astype(bool)))
    if len(examples) != args.samples:
        raise SystemExit(f"cache contains only {len(examples)} usable examples")

    candidates = sorted(Path(".").glob("solvers_agent_task158*/**/*.onnx"))
    candidates.append(args.baseline)
    unique: dict[str, Path] = {}
    aliases: dict[str, list[str]] = {}
    for path in candidates:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        unique.setdefault(digest, path)
        aliases.setdefault(digest, []).append(str(path))

    jobs = [(path, examples) for path in unique.values()]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(evaluate, jobs))
    for digest, path in unique.items():
        row = next(item for item in rows if item["path"] == str(path))
        row["sha256"] = digest
        row["aliases"] = aliases[digest]
    rows.sort(key=lambda item: item.get("expected_points", -math.inf), reverse=True)

    baseline_sha = hashlib.sha256(args.baseline.read_bytes()).hexdigest()
    baseline = next(row for row in rows if row["sha256"] == baseline_sha)
    baseline_expected = baseline.get("expected_points")
    for row in rows:
        if baseline_expected is not None and row.get("expected_points") is not None:
            row["gain_vs_baseline_expected"] = row["expected_points"] - baseline_expected

    payload = {
        "cache": str(args.cache),
        "samples": args.samples,
        "unique_candidates": len(rows),
        "baseline": str(args.baseline),
        "baseline_expected_points": baseline_expected,
        "rows": rows,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for row in rows[:20]:
        print(
            f"{row.get('expected_points', 0):.6f} "
            f"gain={row.get('gain_vs_baseline_expected', 0):+.6f} "
            f"acc={row.get('accuracy', 0):.5f} cost={row.get('cost')} {row['path']}"
        )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
