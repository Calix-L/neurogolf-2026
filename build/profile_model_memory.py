#!/usr/bin/env python3
"""Show scorer-visible tensor memory by node for one NeuroGolf model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from local_scorer import _encode, _sanitize, calculate_params


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--limit", type=int, default=40)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    examples = json.loads((root / "input" / f"task{args.task:03d}.json").read_text())
    grid = (examples.get("train") or examples.get("test") or examples["arc-gen"])[0]["input"]
    probe = _encode(grid)

    model = _sanitize(onnx.load(args.model))
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    outputs = {node.name: list(node.output) for node in inferred.graph.node}
    tensors = {
        item.name: item
        for item in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output)
    }
    io_names = {item.name for item in list(inferred.graph.input) + list(inferred.graph.output)}
    memory: dict[str, int] = {}
    dtypes: dict[str, np.dtype] = {}
    for name, item in tensors.items():
        tensor = item.type.tensor_type
        if not tensor.HasField("shape"):
            continue
        dtype = np.dtype(onnx.helper.tensor_dtype_to_np_dtype(tensor.elem_type))
        dims = [dim.dim_value for dim in tensor.shape.dim]
        if name not in io_names and dims and all(dim > 0 for dim in dims):
            memory[name] = int(np.prod(dims)) * dtype.itemsize
        dtypes[name] = dtype

    options = ort.SessionOptions()
    options.enable_profiling = True
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    session.run(["output"], {"input": probe})
    trace_path = Path(session.end_profiling())
    trace = json.loads(trace_path.read_text())
    trace_path.unlink(missing_ok=True)
    for event in trace:
        if event.get("cat") != "Node" or "output_type_shape" not in event.get("args", {}):
            continue
        node_name = event.get("name", "").replace("_kernel_time", "")
        for index, shape_data in enumerate(event["args"]["output_type_shape"]):
            if node_name not in outputs or index >= len(outputs[node_name]):
                continue
            name = outputs[node_name][index]
            if name in io_names or name not in dtypes:
                continue
            dims = list(shape_data.values())
            memory[name] = max(memory.get(name, 0), int(np.prod(dims)) * dtypes[name].itemsize)

    rows = []
    for node in inferred.graph.node:
        charged = sum(memory.get(name, 0) for name in node.output)
        rows.append((charged, node.op_type, node.name, ",".join(node.output)))
    rows.sort(reverse=True)
    params = calculate_params(model)
    print(f"params={params} memory={sum(memory.values())} cost={params + sum(memory.values())}")
    grouped: dict[str, list[int]] = {}
    for charged, op_type, _, _ in rows:
        grouped.setdefault(op_type, []).append(charged)
    print("\nby op type")
    print(f"{'bytes':>8} {'nodes':>6} {'op'}")
    for op_type, charges in sorted(grouped.items(), key=lambda item: -sum(item[1])):
        print(f"{sum(charges):8d} {len(charges):6d} {op_type}")
    print("\nlargest tensors")
    print(f"{'bytes':>8} {'op':<18} {'node/output'}")
    for charged, op_type, node_name, names in rows[: args.limit]:
        print(f"{charged:8d} {op_type:<18} {node_name} -> {names}")


if __name__ == "__main__":
    main()
