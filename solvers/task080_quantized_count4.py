#!/usr/bin/env python3
"""Quantize the first cross count directly to the exact count==4 mask."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task080_dense_stride_bank.onnx"
OUTPUT = HERE / "task080_dense_stride_qmask.onnx"

model = onnx.load(SOURCE)
nodes = []
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    if output == "safe_name_48":
        node.input[6] = "count4_scale"
        nodes.append(node)
    elif output == "safe_name_49":
        continue
    elif output == "safe_name_50":
        node.op_type = "Mul"
        node.input[:] = ["safe_name_48", "safe_name_45"]
        del node.attribute[:]
        nodes.append(node)
    else:
        nodes.append(node)
del model.graph.node[:]
model.graph.node.extend(nodes)

used = {name for node in nodes for name in node.input}
kept = [x for x in model.graph.initializer if x.name in used]
kept.append(numpy_helper.from_array(np.asarray([7.0], dtype=np.float32), "count4_scale"))
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
