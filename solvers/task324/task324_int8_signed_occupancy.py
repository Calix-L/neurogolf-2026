#!/usr/bin/env python3
"""Evaluate signed orientation packing after normalizing rare dots to one."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task324_int8_signed_orientation.onnx"
OUTPUT = HERE / "task324_int8_signed_occupancy.onnx"

model = onnx.load(SOURCE)
nodes = []
for node in model.graph.node:
    if node.output and node.output[0] == "diag_signed":
        nodes.append(helper.make_node("Min", ["dot_u8", "one_u8"], ["dot_occupancy"]))
        node.input[0] = "dot_occupancy"
    nodes.append(node)
del model.graph.node[:]
model.graph.node.extend(nodes)
model.graph.initializer.append(numpy_helper.from_array(np.asarray(1, np.uint8), "one_u8"))
del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
