#!/usr/bin/env python3
"""Truth-complete task138 with coordinate ray filling instead of four pools."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
model = onnx.load(HERE / "task138_truth24.onnx")
graph = model.graph
del graph.value_info[:]

old_outputs = {
    "fill_down", "fill_up", "fill_right", "fill_left", "fill_vertical",
    "fill_horizontal", "fill_back",
}
first = min(index for index, node in enumerate(graph.node)
            if old_outputs.intersection(node.output))
for node in list(graph.node):
    if old_outputs.intersection(node.output):
        graph.node.remove(node)

graph.initializer.extend([
    numpy_helper.from_array(np.arange(24, dtype=np.uint8).reshape(1, 1, 24, 1),
                            "row_coord"),
    numpy_helper.from_array(np.arange(23, -1, -1, dtype=np.uint8).reshape(1, 1, 24, 1),
                            "row_coord_rev"),
    numpy_helper.from_array(np.arange(23, dtype=np.uint8).reshape(1, 1, 1, 23),
                            "col_coord"),
    numpy_helper.from_array(np.arange(22, -1, -1, dtype=np.uint8).reshape(1, 1, 1, 23),
                            "col_coord_rev"),
    numpy_helper.from_array(np.arange(23, -1, -1, dtype=np.uint8), "row_reverse_lut"),
    numpy_helper.from_array(np.arange(22, -1, -1, dtype=np.uint8), "col_reverse_lut"),
    numpy_helper.from_array(np.array([30], dtype=np.uint8), "absent_threshold"),
])

replacement = [
    helper.make_node("ArgMax", ["inner_color"], ["row_first_i64"],
                     axis=2, keepdims=1, name="row_first"),
    helper.make_node("ArgMax", ["inner_color"], ["row_last_i64"],
                     axis=2, keepdims=1, select_last_index=1, name="row_last_active"),
    helper.make_node("Cast", ["row_first_i64"], ["row_first_u8"],
                     to=TensorProto.UINT8, name="row_first_u8"),
    helper.make_node("ReduceMax", ["inner_color"], ["col_presence_u8"],
                     axes=[2], keepdims=1, name="col_presence"),
    helper.make_node("Cast", ["col_presence_u8"], ["col_presence"],
                     to=TensorProto.BOOL, name="col_presence_bool"),
    helper.make_node("Gather", ["row_reverse_lut", "row_last_i64"],
                     ["row_reverse_threshold"], axis=0, name="row_reverse_threshold"),
    helper.make_node("Where", ["col_presence", "row_first_u8", "absent_threshold"],
                     ["row_forward_threshold"], name="row_forward_or_absent"),
    helper.make_node("Where", ["col_presence", "row_reverse_threshold", "absent_threshold"],
                     ["row_reverse_or_absent"], name="row_reverse_or_absent"),
    helper.make_node("Where", ["reverse_flag_4", "row_coord_rev", "row_coord"],
                     ["selected_row_coord"], name="select_row_coordinates"),
    helper.make_node("Where", ["reverse_flag_4", "row_reverse_or_absent", "row_forward_threshold"],
                     ["selected_row_threshold"], name="select_row_threshold"),
    helper.make_node("GreaterOrEqual", ["selected_row_coord", "selected_row_threshold"],
                     ["vertical_fill_mask"], name="vertical_fill_mask"),

    helper.make_node("ArgMax", ["inner_color"], ["col_first_i64"],
                     axis=3, keepdims=1, name="col_first"),
    helper.make_node("ArgMax", ["inner_color"], ["col_last_i64"],
                     axis=3, keepdims=1, select_last_index=1, name="col_last_active"),
    helper.make_node("Cast", ["col_first_i64"], ["col_first_u8"],
                     to=TensorProto.UINT8, name="col_first_u8"),
    helper.make_node("ReduceMax", ["inner_color"], ["row_presence_u8"],
                     axes=[3], keepdims=1, name="row_presence"),
    helper.make_node("Cast", ["row_presence_u8"], ["row_presence"],
                     to=TensorProto.BOOL, name="row_presence_bool"),
    helper.make_node("Gather", ["col_reverse_lut", "col_last_i64"],
                     ["col_reverse_threshold"], axis=0, name="col_reverse_threshold"),
    helper.make_node("Where", ["row_presence", "col_first_u8", "absent_threshold"],
                     ["col_forward_threshold"], name="col_forward_or_absent"),
    helper.make_node("Where", ["row_presence", "col_reverse_threshold", "absent_threshold"],
                     ["col_reverse_or_absent"], name="col_reverse_or_absent"),
    helper.make_node("Where", ["reverse_flag_4", "col_coord_rev", "col_coord"],
                     ["selected_col_coord"], name="select_col_coordinates"),
    helper.make_node("Where", ["reverse_flag_4", "col_reverse_or_absent", "col_forward_threshold"],
                     ["selected_col_threshold"], name="select_col_threshold"),
    helper.make_node("GreaterOrEqual", ["selected_col_coord", "selected_col_threshold"],
                     ["horizontal_fill_mask"], name="horizontal_fill_mask"),

    helper.make_node("Where", ["vertical_fill_mask", "active_color_4", "u8_zero"],
                     ["vertical_fill"], name="paint_vertical"),
    helper.make_node("Where", ["horizontal_fill_mask", "active_color_4", "u8_zero"],
                     ["horizontal_fill"], name="paint_horizontal"),
    helper.make_node("Where", ["transpose_flag_4", "horizontal_fill", "vertical_fill"],
                     ["fill_back"], name="select_fill_axis"),
]
for offset, node in enumerate(replacement):
    graph.node.insert(first + offset, node)

onnx.checker.check_model(model, full_check=True)
target = HERE / "task138_coordinate_fill.onnx"
onnx.save(model, target)
print(target)
