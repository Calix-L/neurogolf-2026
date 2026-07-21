#!/usr/bin/env python3
"""Use strict left/right red predicates to remove two 8x10 masks."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v204_pool" / "task381.onnx"
OUT = Path(__file__).resolve().parent / "task381_strict_sides.onnx"


def main() -> None:
    model = onnx.load(SRC)
    # For the normal binary code, threshold 2^(c+1) means a red exists
    # strictly to the right.  For the reversed code, 2^(10-c) means one
    # exists strictly to the left.
    replacements = {
        "thr": np.asarray([2 ** (c + 1) for c in range(10)], dtype=np.float32),
        "thr_rev": np.asarray([2 ** (10 - c) for c in range(10)], dtype=np.float32),
    }
    kept_init = []
    for tensor in model.graph.initializer:
        if tensor.name in replacements:
            kept_init.append(numpy_helper.from_array(replacements[tensor.name], name=tensor.name))
        else:
            kept_init.append(tensor)
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_init)

    nodes = []
    for node in model.graph.node:
        out = node.output[0] if node.output else ""
        if out in {"span", "not_red"}:
            continue
        if out == "maroon8":
            node.input[:] = ["left_seen", "right_seen"]
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    values = [vi for vi in model.graph.value_info if vi.name not in {"span", "not_red"}]
    del model.graph.value_info[:]
    model.graph.value_info.extend(values)
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
