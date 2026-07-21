#!/usr/bin/env python3
"""Probe a smaller primary TopK on the exact shifted-sentinel task173 solver."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task173_shifted_sentinel.onnx"
TARGET = HERE / "task173_shifted_sentinel_k17.onnx"

model = onnx.load(SOURCE)
graph = model.graph
for index, item in enumerate(graph.initializer):
    if item.name == "kK":
        graph.initializer[index].CopyFrom(numpy_helper.from_array(np.asarray([17], np.int64), "kK"))
        break
del graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, TARGET)
print(TARGET)
