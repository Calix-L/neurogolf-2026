#!/usr/bin/env python3
"""Probe direct encoded-label matching without a separate black plane."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task363_compact_labels.onnx"
OUTPUT = HERE / "task363_no_black_plane.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = [node for node in model.graph.node
             if node.output[0] not in {"black_b", "black_u8"}]
    for node in nodes:
        if node.output[0] == "score_u8":
            node.input[0] = "label_u8"

    replacements = {
        "label_weights": np.array([1, 0, 2, 0, 0, 32, 0, 0, 0, 0],
                                  dtype=np.float32).reshape(1, 10, 1, 1),
        "levels6_new": np.array([1, 255, 2, 255, 255, 32],
                                dtype=np.uint8).reshape(1, 6, 1, 1),
    }
    initializers = []
    for item in model.graph.initializer:
        if item.name in replacements:
            initializers.append(numpy_helper.from_array(replacements[item.name], item.name))
        else:
            initializers.append(item)
    used = {name for node in nodes for name in node.input}
    initializers = [item for item in initializers if item.name in used]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
