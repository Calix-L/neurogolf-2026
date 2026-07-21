"""Batch current rolling models through onnxscript optimizer and onnxsim."""

from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import onnx
import onnxscript
import onnxsim

from opt_common import fast_cost


def optimize(job: tuple[str, str]) -> tuple[str, int, int, str]:
    source_s, output_s = job
    source, output = Path(source_s), Path(output_s)
    try:
        model = onnx.load(source)
        model = onnxscript.optimizer.optimize(
            model, num_iterations=32, onnx_shape_inference=True
        )
        model, ok = onnxsim.simplify(model, check_n=0)
        if not ok:
            return source.stem, 0, 0, "onnxsim_not_ok"
        onnx.checker.check_model(model, full_check=True)
        before = fast_cost(source.read_bytes())
        raw = model.SerializeToString()
        after = fast_cost(raw)
        if after >= before:
            return source.stem, before, after, "not_smaller"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(raw)
        return source.stem, before, after, "saved"
    except Exception as exc:  # candidates are independently audited afterward
        return source.stem, 0, 0, f"{type(exc).__name__}:{str(exc)[:80]}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    jobs = [(str(path), str(args.output / path.name)) for path in args.source.glob("task*.onnx")]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(optimize, jobs)
    saved = [row for row in rows if row[3] == "saved"]
    failed = [row for row in rows if row[3] not in ("saved", "not_smaller")]
    print("saved", len(saved), sorted(saved, key=lambda row: row[2] - row[1])[:50])
    print("failed", len(failed), failed[:30])


if __name__ == "__main__":
    main()
