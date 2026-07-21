#!/usr/bin/env python3
"""Replace symbolic ONNX value_info dimensions with first-probe trace shapes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


def encode(grid: list[list[int]]) -> np.ndarray:
    result = np.zeros((1, 10, 30, 30), np.float32)
    for row, values in enumerate(grid[:30]):
        for col, color in enumerate(values[:30]):
            if 0 <= color < 10:
                result[0, color, row, col] = 1.0
    return result


def first_probe(task: int, input_dir: Path) -> np.ndarray:
    raw = json.loads((input_dir / f"task{task:03d}.json").read_text())
    examples = raw.get("train") or raw.get("test") or raw.get("arc-gen")
    return encode(examples[0]["input"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--input-dir", type=Path, default=Path("input"))
    args = parser.parse_args()

    model = onnx.load(args.model)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    output_names: dict[str, list[str]] = {}
    for index, node in enumerate(model.graph.node):
        name = node.output[0] if node.output and node.output[0] else f"probe_node_{index}"
        node.name = name
        output_names[name] = list(node.output)

    options = ort.SessionOptions()
    options.enable_profiling = True
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.profile_file_prefix = f"concretize_{args.task:03d}"
    session = ort.InferenceSession(model.SerializeToString(), options,
                                   providers=["CPUExecutionProvider"])
    session.run([model.graph.output[0].name], {model.graph.input[0].name: first_probe(args.task, args.input_dir)})
    trace_path = Path(session.end_profiling())
    trace = json.loads(trace_path.read_text())
    trace_path.unlink(missing_ok=True)

    traced: dict[str, list[int]] = {}
    for event in trace:
        shapes = event.get("args", {}).get("output_type_shape")
        if event.get("cat") != "Node" or not shapes:
            continue
        node_name = event.get("name", "").replace("_kernel_time", "")
        outputs = output_names.get(node_name, [])
        for index, shape_data in enumerate(shapes):
            if index < len(outputs):
                traced[outputs[index]] = [int(x) for x in next(iter(shape_data.values()))]

    repaired = 0
    for value in model.graph.value_info:
        tensor_type = value.type.tensor_type
        if not tensor_type.HasField("shape"):
            continue
        dims = traced.get(value.name)
        if dims is None or len(dims) != len(tensor_type.shape.dim):
            continue
        if any(dim.HasField("dim_param") or not dim.HasField("dim_value") or dim.dim_value <= 0
               for dim in tensor_type.shape.dim):
            for dim, size in zip(tensor_type.shape.dim, dims):
                dim.ClearField("dim_param")
                dim.dim_value = size
            repaired += 1

    onnx.checker.check_model(model, full_check=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.output)
    print(f"repaired={repaired} output={args.output}")


if __name__ == "__main__":
    main()
