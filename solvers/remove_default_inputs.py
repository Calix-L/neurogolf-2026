"""Remove explicit ONNX inputs that equal their schema defaults."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def rewrite(source: Path, output: Path) -> int:
    model = onnx.load(source)
    arrays = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}
    changed = 0
    for node in model.graph.node:
        if node.op_type == "Slice" and len(node.input) >= 5:
            steps = arrays.get(node.input[4])
            axes = arrays.get(node.input[3])
            starts = arrays.get(node.input[1])
            if steps is not None and np.all(steps == 1):
                if (
                    axes is not None
                    and starts is not None
                    and np.array_equal(axes.reshape(-1), np.arange(starts.size))
                ):
                    node.input[:] = node.input[:3]
                else:
                    node.input[:] = node.input[:4]
                changed += 1
        elif node.op_type == "Pad" and len(node.input) >= 3 and node.input[2]:
            value = arrays.get(node.input[2])
            if value is not None and value.size == 1 and value.item() == 0:
                if len(node.input) >= 4:
                    node.input[2] = ""
                else:
                    node.input[:] = node.input[:2]
                changed += 1
        elif node.op_type in ("Conv", "ConvTranspose") and len(node.input) >= 3:
            bias = arrays.get(node.input[2])
            if bias is not None and np.all(bias == 0):
                node.input[:] = node.input[:2]
                changed += 1
        elif node.op_type == "Gemm" and len(node.input) >= 3:
            bias = arrays.get(node.input[2])
            if bias is not None and np.all(bias == 0):
                node.input[:] = node.input[:2]
                changed += 1
    if not changed:
        return 0
    live = {name for node in model.graph.node for name in node.input if name}
    kept = [item for item in model.graph.initializer if item.name in live]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)
    return changed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(rewrite(args.source, args.output))


if __name__ == "__main__":
    main()
