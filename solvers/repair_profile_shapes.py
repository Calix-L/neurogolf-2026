#!/usr/bin/env python3
"""Make fixed-shape scorer metadata from one representative ORT profile.

This is intended for public candidates that already pass every functional
example but are rejected as unscorable solely because ONNX shape inference
leaves one or more intermediate dimensions symbolic.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import onnx
import onnxruntime as ort
from onnx import helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit_candidates import encode
from local_scorer import _sanitize


def representative(task: int):
    raw = json.loads((ROOT / "input" / f"task{task:03d}.json").read_text())
    for split in ("train", "test", "arc-gen"):
        for example in raw.get(split, []):
            if example.get("input"):
                return encode(example["input"])
    raise ValueError(f"task{task:03d} has no representative input")


def repair(source: Path, destination: Path, task: int) -> None:
    model = _sanitize(onnx.load(source))
    if model is None:
        raise ValueError(f"sanitize failed: {source}")

    options = ort.SessionOptions()
    options.enable_profiling = True
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.profile_file_prefix = f"shape_repair_{task:03d}_{os.getpid()}"
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    session.run(["output"], {"input": representative(task)})
    trace_path = Path(session.end_profiling())
    trace = json.loads(trace_path.read_text())
    trace_path.unlink(missing_ok=True)

    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    tmap = {
        item.name: item
        for item in list(inferred.graph.input)
        + list(inferred.graph.value_info)
        + list(inferred.graph.output)
    }
    node_outputs = {node.name: list(node.output) for node in model.graph.node}
    profiled: dict[str, list[int]] = {}
    for event in trace:
        args = event.get("args", {})
        if event.get("cat") != "Node" or "output_type_shape" not in args:
            continue
        node_name = event.get("name", "").removesuffix("_kernel_time")
        for output_name, shape_record in zip(
            node_outputs.get(node_name, []), args["output_type_shape"]
        ):
            if not shape_record:
                continue
            dims = next(iter(shape_record.values()))
            profiled[output_name] = [int(dim) for dim in dims]

    del model.graph.value_info[:]
    graph_io = {item.name for item in list(model.graph.input) + list(model.graph.output)}
    for node in model.graph.node:
        for output_name in node.output:
            if not output_name or output_name in graph_io:
                continue
            item = tmap.get(output_name)
            if item is None or not item.type.HasField("tensor_type"):
                continue
            dtype = item.type.tensor_type.elem_type
            shape = profiled.get(output_name)
            if shape is None:
                dims = item.type.tensor_type.shape.dim
                if any(not dim.HasField("dim_value") or dim.dim_value <= 0 for dim in dims):
                    raise ValueError(f"no concrete profile shape for {output_name}")
                shape = [dim.dim_value for dim in dims]
            model.graph.value_info.append(
                helper.make_tensor_value_info(output_name, dtype, shape)
            )

    onnx.checker.check_model(model, full_check=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, destination)
    print(destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--task", action="append", type=int, required=True)
    args = parser.parse_args()
    for task in args.task:
        repair(
            ROOT / args.source_root / f"task{task:03d}.onnx",
            ROOT / args.output_root / f"task{task:03d}.onnx",
            task,
        )


if __name__ == "__main__":
    main()
