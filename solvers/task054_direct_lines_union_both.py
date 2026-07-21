#!/usr/bin/env python3
"""Also union duplicate horizontal row slots in task054's direct painter."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task054_direct_lines_union.onnx"
TARGET = HERE / "task054_direct_lines_union_both.onnx"

model = onnx.load(SOURCE)
graph = model.graph
paint = next(node for node in graph.node if node.output and node.output[0] == "direct_h_paint")
paint.input[0] = "direct_h_union"
paint_index = list(graph.node).index(paint)
nodes = [
    helper.make_node("Equal", ["safe_name_309", "safe_name_308"], ["direct_h_same_row"]),
    helper.make_node("Cast", ["direct_h_same_row"], ["direct_h_same_row_u8"],
                     to=TensorProto.UINT8),
    helper.make_node("Cast", ["vs_h_lines_u8"], ["direct_h_flags_u8"],
                     to=TensorProto.UINT8),
    helper.make_node(
        "QLinearMatMul",
        ["direct_h_same_row_u8", "direct_v_scale", "direct_v_zero",
         "direct_h_flags_u8", "direct_v_scale", "direct_v_zero",
         "direct_v_scale", "direct_v_zero"],
        ["direct_h_counts"],
    ),
    helper.make_node("Greater", ["direct_h_counts", "direct_v_zero"],
                     ["direct_h_union"]),
]
for offset, node in enumerate(nodes):
    graph.node.insert(paint_index + offset, node)
del graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, TARGET)
print(TARGET)
