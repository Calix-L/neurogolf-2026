#!/usr/bin/env python3
"""Detect task162's all-black 3x3 holes with the direct 3x3 predicate."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
model = onnx.load(ROOT / "tmp_v98" / "task162.onnx")
graph = model.graph

weight_init = next(item for item in graph.initializer if item.name == "W4")
graph.initializer.remove(weight_init)
weight = np.zeros((1, 10, 3, 3), dtype=np.float32)
weight[0, 0, :, :] = 1.0
graph.initializer.append(numpy_helper.from_array(weight, name="W4"))

threshold = next(item for item in graph.initializer if item.name == "thr")
threshold.CopyFrom(numpy_helper.from_array(np.asarray(8, dtype=np.uint8), name="thr"))

conv = next(node for node in graph.node if node.op_type == "Conv")
for attribute in conv.attribute:
    if attribute.name == "kernel_shape":
        attribute.ints[:] = [3, 3]
    elif attribute.name == "pads":
        attribute.ints[:] = [0, 0, -10, -10]

onnx.checker.check_model(model, full_check=True)
target = HERE / "task162_kernel3.onnx"
onnx.save(model, target)
print(target)
