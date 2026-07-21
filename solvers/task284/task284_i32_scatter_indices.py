#!/usr/bin/env python3
"""Narrow task284's bounded ScatterND coordinates from INT64 to INT32."""

from copy import deepcopy
from pathlib import Path

import onnx
from onnx import TensorProto


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "tmp_v197_pool" / "task284.onnx"
TARGET = HERE / "task284_i32_scatter_indices.onnx"

model = onnx.load(SOURCE)
for node in model.graph.node:
    if node.output and node.output[0] == "idx":
        attr = next(item for item in node.attribute if item.name == "to")
        attr.i = TensorProto.INT32

del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
HERE.mkdir(parents=True, exist_ok=True)
onnx.save(model, TARGET)
print(TARGET)
