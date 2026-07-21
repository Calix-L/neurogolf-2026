#!/usr/bin/env python3
"""Repair duplicate vertical-line columns in the direct-paint task054 graph."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task054_direct_lines.onnx"
TARGET = HERE / "task054_direct_lines_union.onnx"

model = onnx.load(SOURCE)
graph = model.graph

paint = next(node for node in graph.node if node.output and node.output[0] == "direct_v_paint")
paint.input[0] = "direct_v_union"
paint_index = list(graph.node).index(paint)

nodes = [
    helper.make_node("Equal", ["safe_name_324", "vs_cols4"], ["direct_v_same_col"]),
    helper.make_node("Cast", ["direct_v_same_col"], ["direct_v_same_col_u8"],
                     to=TensorProto.UINT8),
    helper.make_node("Cast", ["safe_name_313"], ["direct_v_flags_u8"],
                     to=TensorProto.UINT8),
    helper.make_node(
        "QLinearMatMul",
        ["direct_v_flags_u8", "direct_v_scale", "direct_v_zero",
         "direct_v_same_col_u8", "direct_v_scale", "direct_v_zero",
         "direct_v_scale", "direct_v_zero"],
        ["direct_v_counts"],
    ),
    helper.make_node("Greater", ["direct_v_counts", "direct_v_zero"],
                     ["direct_v_union"]),
]
for offset, node in enumerate(nodes):
    graph.node.insert(paint_index + offset, node)

graph.initializer.extend([
    numpy_helper.from_array(np.asarray(1.0, np.float32), "direct_v_scale"),
    numpy_helper.from_array(np.asarray(0, np.uint8), "direct_v_zero"),
])
del graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, TARGET)
print(TARGET)
