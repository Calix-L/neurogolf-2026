#!/usr/bin/env python3
"""Build task138 with a dynamic bbox/core instead of the fixed 23x23 workspace."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v182_pool" / "task138.onnx"
HERE = Path(__file__).resolve().parent
TARGET = HERE / "task138_dynamic_bbox.onnx"


def node(op_type, inputs, outputs, **attrs):
    return helper.make_node(op_type, inputs, outputs, **attrs)


model = onnx.load(SOURCE)
graph = model.graph
prefix = list(graph.node[:18])

new_inits = {
    "i32_23": np.asarray([23], np.int32),
    "i32_30": np.asarray([30], np.int32),
    "slice_axes23": np.asarray([2, 3], np.int32),
    "core_starts": np.asarray([1, 1], np.int32),
    "slice_axis2": np.asarray([2], np.int32),
    "pad_prefix6": np.zeros(6, np.int64),
}
graph.initializer.extend(numpy_helper.from_array(value, name) for name, value in new_inits.items())

nodes = [
    node("Add", ["row_top", "i32_one"], ["bbox_row_start"]),
    node("Add", ["col_left", "i32_one"], ["bbox_col_start"]),
    node("Add", ["row_span_minus_one", "i32_one"], ["bbox_height"]),
    node("Add", ["col_span_minus_one", "i32_one"], ["bbox_width"]),
    node("Min", ["bbox_height", "i32_23"], ["crop_height"]),
    node("Min", ["bbox_width", "i32_23"], ["crop_width"]),
    node("Add", ["bbox_row_start", "crop_height"], ["bbox_row_end"]),
    node("Add", ["bbox_col_start", "crop_width"], ["bbox_col_end"]),
    node("Concat", ["bbox_row_start", "bbox_col_start"], ["bbox_starts"], axis=0),
    node("Concat", ["bbox_row_end", "bbox_col_end"], ["bbox_ends"], axis=0),
    node("Slice", ["color_grid", "bbox_starts", "bbox_ends", "slice_axes23"], ["bbox_color"]),
    node("Min", ["row_span_minus_one", "i32_23"], ["core_row_end"]),
    node("Min", ["col_span_minus_one", "i32_23"], ["core_col_end"]),
    node("Concat", ["core_row_end", "core_col_end"], ["core_ends"], axis=0),
    node("Slice", ["bbox_color", "core_starts", "core_ends", "slice_axes23"], ["core_color"]),
    node("ReduceMax", ["core_color"], ["active_color_4"], axes=[2, 3], keepdims=1),
    node("GatherND", ["bbox_color", "top_probe_idx"], ["top_color_4"]),
    node("Gather", ["bbox_color", "i32_one"], ["side_probe_row"], axis=2),
    node("Gather", ["side_probe_row", "i32_zero"], ["left_color_4"], axis=3),
    node("Gather", ["side_probe_row", "col_span_minus_one"], ["right_color_4"], axis=3),
    node("Equal", ["active_color_4", "top_color_4"], ["top_match_4"]),
    node("Equal", ["active_color_4", "left_color_4"], ["left_match_4"]),
    node("Equal", ["active_color_4", "right_color_4"], ["right_match_4"]),
    node("Or", ["left_match_4", "right_match_4"], ["transpose_flag_4"]),
    node("Or", ["top_match_4", "left_match_4"], ["reverse_flag_4"]),
    node("MaxPool", ["core_color"], ["fill_v_forward"], kernel_shape=[24, 1], pads=[23, 0, 0, 0]),
    node("MaxPool", ["core_color"], ["fill_v_reverse"], kernel_shape=[24, 1], pads=[0, 0, 23, 0]),
    node("MaxPool", ["core_color"], ["fill_h_forward"], kernel_shape=[1, 24], pads=[0, 23, 0, 0]),
    node("MaxPool", ["core_color"], ["fill_h_reverse"], kernel_shape=[1, 24], pads=[0, 0, 0, 23]),
    node("Where", ["reverse_flag_4", "fill_v_reverse", "fill_v_forward"], ["fill_v"]),
    node("Where", ["reverse_flag_4", "fill_h_reverse", "fill_h_forward"], ["fill_h"]),
    node("Where", ["transpose_flag_4", "fill_h", "fill_v"], ["fill_core"]),
    node("Concat", ["i32_one", "i32_zero"], ["left_starts"], axis=0),
    node("Concat", ["core_row_end", "i32_one"], ["left_ends"], axis=0),
    node("Slice", ["bbox_color", "left_starts", "left_ends", "slice_axes23"], ["left_border"]),
    node("Concat", ["i32_one", "core_col_end"], ["right_starts"], axis=0),
    node("Concat", ["core_row_end", "crop_width"], ["right_ends"], axis=0),
    node("Slice", ["bbox_color", "right_starts", "right_ends", "slice_axes23"], ["right_border"]),
    node("Concat", ["left_border", "fill_core", "right_border"], ["bbox_middle"], axis=3),
    node("Gather", ["bbox_color", "i32_zero"], ["top_border"], axis=2),
    node("Slice", ["bbox_color", "core_row_end", "crop_height", "slice_axis2"], ["bottom_border"]),
    node("Concat", ["top_border", "bbox_middle", "bottom_border"], ["color_grid_out"], axis=2),
    node("Sub", ["i32_30", "crop_height"], ["pad_bottom_i32"]),
    node("Sub", ["i32_30", "crop_width"], ["pad_right_i32"]),
    node("Concat", ["pad_bottom_i32", "pad_right_i32"], ["pad_tail_i32"], axis=0),
    node("Cast", ["pad_tail_i32"], ["pad_tail_i64"], to=onnx.TensorProto.INT64),
    node("Concat", ["pad_prefix6", "pad_tail_i64"], ["pad_dynamic"], axis=0),
    node("Pad", ["color_grid_out", "pad_dynamic", "u8_ten"], ["color_grid_clamped"], mode="constant"),
    node("Equal", ["color_grid_clamped", "color_range_4"], ["output"]),
]

del graph.node[:]
graph.node.extend(prefix + nodes)
used = {name for item in graph.node for name in item.input if name}
kept = [item for item in graph.initializer if item.name in used]
del graph.initializer[:]
graph.initializer.extend(kept)
del graph.value_info[:]

model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
HERE.mkdir(parents=True, exist_ok=True)
onnx.save(model, TARGET)
print(TARGET)
