"""Shrink constant elementwise operands along broadcastable dimensions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ELEMENTWISE = {
    "Add", "Sub", "Mul", "Div", "Mod", "Pow", "Equal", "Less",
    "LessOrEqual", "Greater", "GreaterOrEqual", "And", "Or", "Xor",
    "Max", "Min", "Where", "Sum",
}


def compact_array(array: np.ndarray) -> np.ndarray:
    result = array
    for axis in range(result.ndim):
        if result.shape[axis] <= 1:
            continue
        first = np.take(result, [0], axis=axis)
        if np.array_equal(result, np.broadcast_to(first, result.shape)):
            result = first
    return result


def rewrite(source: Path, output: Path) -> int:
    model = onnx.load(source)
    uses = {item.name: [] for item in model.graph.initializer}
    for node in model.graph.node:
        for name in node.input:
            if name in uses:
                uses[name].append(node.op_type)
    replacements = {}
    saved = 0
    for item in model.graph.initializer:
        if not uses[item.name] or any(op not in ELEMENTWISE for op in uses[item.name]):
            continue
        array = numpy_helper.to_array(item)
        if array.ndim == 0:
            continue
        compact = compact_array(array)
        if compact.size < array.size:
            replacements[item.name] = numpy_helper.from_array(compact, item.name)
            saved += int(array.size - compact.size)
    if not replacements:
        return 0
    kept = [replacements.get(item.name, item) for item in model.graph.initializer]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    retained_vi = [item for item in model.graph.value_info if item.name not in replacements]
    del model.graph.value_info[:]
    model.graph.value_info.extend(retained_vi)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(rewrite(args.source, args.output))
