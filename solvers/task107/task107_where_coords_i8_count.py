#!/usr/bin/env python3
"""Fuse task107 coordinate selectors and keep the tiny equality count int8."""

from pathlib import Path
import onnx
from onnx import TensorProto, helper

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)
model = onnx.load(ROOT / "tmp_v98" / "task107.onnx")
graph = model.graph

# Cast the scalar sum directly to int8; avoid the INT32 subtraction round trip.
cast_s = next(node for node in graph.node if "S__i32" in node.output)
sub_fi = next(node for node in graph.node if "fi32" in node.output)
cast_fi = next(node for node in graph.node if "fi" in node.output)
cast_s.output[:] = ["S8"]
cast_s.attribute[0].i = TensorProto.INT8
sub_fi.input[:] = ["i6_8", "S8"]
sub_fi.output[:] = ["fi"]
graph.node.remove(cast_fi)
graph.initializer.append(helper.make_tensor("i6_8", TensorProto.INT8, [], [6]))

# Replace arithmetic boolean selection with direct Where nodes.
remove_outputs = {
    "row1", "col1", "r1c1", "R_TL_d", "R_TL_m", "R_TL",
    "C_TL_d", "C_TL_m", "C_TL", "R_TR_m", "R_TR",
    "C_TR_d", "C_TR_m", "C_TR", "R_BL_d", "R_BL_m", "R_BL",
    "C_BL_m", "C_BL",
}
insert_at = next(i for i, node in enumerate(graph.node) if "row1b" in node.output) + 1
for node in list(graph.node):
    if remove_outputs.intersection(node.output):
        graph.node.remove(node)
selection = [
    helper.make_node("And", ["row1b", "col1b"], ["r1c1b"], name="both_one"),
    helper.make_node("Where", ["r1c1b", "top_r", "rp2f"], ["R_TL"], name="select_R_TL"),
    helper.make_node("Where", ["r1c1b", "left_c", "cp2f"], ["C_TL"], name="select_C_TL"),
    helper.make_node("Where", ["row1b", "top_r", "rp2f"], ["R_TR"], name="select_R_TR"),
    helper.make_node("Where", ["row1b", "right_c", "cp2f"], ["C_TR"], name="select_C_TR"),
    helper.make_node("Where", ["col1b", "bot_r", "rp2f"], ["R_BL"], name="select_R_BL"),
    helper.make_node("Where", ["col1b", "left_c", "cp2f"], ["C_BL"], name="select_C_BL"),
]
# Recompute insertion after removals, immediately after col1b is available.
insert_at = next(i for i, node in enumerate(graph.node) if "col1b" in node.output) + 1
for offset, node in enumerate(selection):
    graph.node.insert(insert_at + offset, node)

for value in list(graph.value_info):
    if value.name in remove_outputs or value.name in {"S__i32", "fi32"}:
        graph.value_info.remove(value)

onnx.checker.check_model(model, full_check=True)
target = HERE / "task107_where_coords_i8_count.onnx"
onnx.save(model, target)
print(target)
