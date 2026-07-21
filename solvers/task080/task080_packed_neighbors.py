#!/usr/bin/env python3
"""Pack orthogonal and diagonal neighbor counts into one UINT8 convolution."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task080_fp16_coords.onnx"
OUTPUT = HERE / "task080_packed_neighbors.onnx"

model = onnx.load(SOURCE)

packed = np.array(
    [[[[1, 32, 1], [32, 0, 32], [1, 32, 1]]]], dtype=np.uint8
)
initializers = []
for item in model.graph.initializer:
    if item.name == "safe_name_11":
        initializers.append(numpy_helper.from_array(packed, item.name))
    elif item.name == "safe_name_17":
        continue
    else:
        initializers.append(item)
initializers.extend(
    [
        numpy_helper.from_array(np.array([31], dtype=np.uint8), "packed_31"),
        numpy_helper.from_array(np.array([32], dtype=np.uint8), "packed_32"),
    ]
)
del model.graph.initializer[:]
model.graph.initializer.extend(initializers)

nodes = []
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    if output == "safe_name_57":
        node.input[1] = "packed_31"
    elif output == "safe_name_64":
        node.op_type = "Mod"
        del node.input[:]
        node.input.extend(["safe_name_56", "packed_32"])
        del node.attribute[:]
    nodes.append(node)
del model.graph.node[:]
model.graph.node.extend(nodes)

del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
