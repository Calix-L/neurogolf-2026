#!/usr/bin/env python3
"""Pack orthogonal and diagonal center adjacency into one uint8 convolution."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task080_dense_stride_direct_palette.onnx"
OUTPUT = HERE / "task080_dense_stride_packed_neighbors.onnx"

model = onnx.load(SOURCE)
nodes = []
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    if output == "safe_name_56":
        node.input[3] = "packed_neighbor_w"
        nodes.append(node)
    elif output == "safe_name_57":
        node.op_type = "Equal"
        node.input[:] = ["safe_name_56", "one_u8"]
        del node.attribute[:]
        nodes.append(node)
    elif output == "safe_name_64":
        continue
    elif output == "safe_name_65":
        node.input[:] = ["safe_name_56", "diag_threshold"]
        nodes.append(node)
    else:
        nodes.append(node)
del model.graph.node[:]
model.graph.node.extend(nodes)

packed = np.asarray([[[[8, 1, 8], [1, 0, 1], [8, 1, 8]]]], dtype=np.uint8)
model.graph.initializer.extend([
    numpy_helper.from_array(packed, "packed_neighbor_w"),
    numpy_helper.from_array(np.asarray([4], dtype=np.uint8), "diag_threshold"),
])
used = {name for node in nodes for name in node.input}
kept = [x for x in model.graph.initializer if x.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
