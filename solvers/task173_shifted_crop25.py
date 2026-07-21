#!/usr/bin/env python3
"""Crop one unused work-grid row from the exact shifted task173 solver."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task173_shifted_sentinel.onnx"
TARGET = HERE / "task173_shifted_sentinel_crop25.onnx"

model = onnx.load(SOURCE)
graph = model.graph
conv = next(node for node in graph.node if "labf" in node.output)
for attr in conv.attribute:
    if attr.name == "pads":
        del attr.ints[:]
        attr.ints.extend([0, 0, -5, -4])

updates = {
    "sh900": np.asarray([650], np.int64),
    "sh4d": np.asarray([1, 1, 25, 26], np.int64),
    "compact_pads_0": np.asarray([0, 0, 5, 4], np.int64),
    "o_d": np.asarray(-624, np.int32),
    "o_r": np.asarray(-649, np.int32),
    "o_dr": np.asarray(-623, np.int32),
    "o_ph": np.asarray(-648, np.int32),
    "o_pv": np.asarray(-598, np.int32),
    "o_px": np.asarray(-596, np.int32),
    "LUT": np.asarray(
        [
            [0, 0, 0, 0],
            [-27, -25, -625, -623],
            [-26, -624, -1, -649],
            [-1, -649, -1, -649],
            [-26, -624, -26, -624],
        ],
        np.int32,
    ),
}
for index, item in enumerate(graph.initializer):
    if item.name in updates:
        graph.initializer[index].CopyFrom(numpy_helper.from_array(updates[item.name], item.name))

del graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, TARGET)
print(TARGET)
