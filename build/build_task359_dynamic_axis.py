#!/usr/bin/env python3
"""Build task359 with one orientation-selected ReduceSum/ArgMax branch.

The two scalar Einsums decide whether stripes are vertical.  A dynamic axes
input then makes one ReduceSum collapse rows or columns.  Since both runtime
results contain 300 values, the selected label line can be reshaped and
expanded back to the fixed 30x30 canvas.
"""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "solvers_agent_task359_dynamic_axis/task359_dynamic_axis.onnx"


def vi(name, dtype, shape):
    return helper.make_tensor_value_info(name, dtype, shape)


nodes = [
    helper.make_node("Einsum", ["input", "input"], ["pc"], equation="nchw,ncjw->"),
    helper.make_node("Einsum", ["input", "input"], ["pr"], equation="nchw,nchv->"),
    helper.make_node("GreaterOrEqual", ["pc", "pr"], ["vert"]),
    # vertical: sum rows (axis 2); horizontal: sum columns (axis 3)
    helper.make_node("Where", ["vert", "axis_v", "axis_h"], ["reduce_axis"]),
    helper.make_node("ReduceSum", ["input", "reduce_axis"], ["counts"], keepdims=0),
    helper.make_node("ArgMax", ["counts"], ["arg_i"], axis=1, keepdims=0),
    # 0 is padding; value 10 cannot equal any color id.
    helper.make_node("Gather", ["label_lut", "arg_i"], ["labels"], axis=0),
    # [1,1,30] -> vertical line, [1,30,1] -> horizontal line.
    helper.make_node("Where", ["vert", "shape_v", "shape_h"], ["line_shape"]),
    helper.make_node("Reshape", ["labels", "line_shape"], ["label_line"]),
    helper.make_node("Equal", ["color_ids", "label_line"], ["onehot_line"]),
    # Sum over colors: every valid selected-axis position equals the exact
    # perpendicular grid extent, even when its color is corrupted.
    helper.make_node("ReduceSum", ["counts", "channel_axis"], ["line_total"], keepdims=0),
    helper.make_node("ReduceMax", ["line_total"], ["perp_extent"], axes=[0, 1], keepdims=0),
    helper.make_node("Range", ["range_start", "range_stop", "range_delta"], ["coords"]),
    helper.make_node("Less", ["coords", "perp_extent"], ["valid_line"]),
    helper.make_node("Where", ["vert", "mask_shape_v", "mask_shape_h"], ["mask_shape"]),
    helper.make_node("Reshape", ["valid_line", "mask_shape"], ["valid_mask"]),
    # Broadcasting both narrow lines directly into the graph output is free.
    helper.make_node("And", ["onehot_line", "valid_mask"], ["output"]),
]

initializers = [
    numpy_helper.from_array(np.array([2], dtype=np.int64), "axis_v"),
    numpy_helper.from_array(np.array([3], dtype=np.int64), "axis_h"),
    numpy_helper.from_array(np.array([10, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.uint8), "label_lut"),
    numpy_helper.from_array(np.array([1, 1, 30], dtype=np.int64), "shape_v"),
    numpy_helper.from_array(np.array([1, 30, 1], dtype=np.int64), "shape_h"),
    numpy_helper.from_array(np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "color_ids"),
    numpy_helper.from_array(np.array([1], dtype=np.int64), "channel_axis"),
    numpy_helper.from_array(np.array(0, dtype=np.float32), "range_start"),
    numpy_helper.from_array(np.array(30, dtype=np.float32), "range_stop"),
    numpy_helper.from_array(np.array(1, dtype=np.float32), "range_delta"),
    numpy_helper.from_array(np.array([1, 1, 30, 1], dtype=np.int64), "mask_shape_v"),
    numpy_helper.from_array(np.array([1, 1, 1, 30], dtype=np.int64), "mask_shape_h"),
]

# Dynamic axes/shapes prevent complete standard shape inference.  Supplying
# concrete same-size runtime representatives satisfies the official static
# memory audit; the profiler later replaces them with actual runtime sizes.
value_info = [
    vi("pc", TensorProto.FLOAT, []),
    vi("pr", TensorProto.FLOAT, []),
    vi("vert", TensorProto.BOOL, []),
    vi("reduce_axis", TensorProto.INT64, [1]),
    vi("counts", TensorProto.FLOAT, [1, 10, 30]),
    vi("arg_i", TensorProto.INT64, [1, 30]),
    vi("labels", TensorProto.UINT8, [1, 30]),
    vi("line_shape", TensorProto.INT64, [3]),
    vi("label_line", TensorProto.UINT8, [1, 1, 30]),
    vi("onehot_line", TensorProto.BOOL, [1, 10, 1, 30]),
    vi("line_total", TensorProto.FLOAT, [1, 30]),
    vi("perp_extent", TensorProto.FLOAT, []),
    vi("coords", TensorProto.FLOAT, [30]),
    vi("valid_line", TensorProto.BOOL, [30]),
    vi("mask_shape", TensorProto.INT64, [4]),
    vi("valid_mask", TensorProto.BOOL, [1, 1, 30, 1]),
]

graph = helper.make_graph(
    nodes,
    "task359_dynamic_axis",
    [vi("input", TensorProto.FLOAT, [1, 10, 30, 30])],
    [vi("output", TensorProto.BOOL, [1, 10, 30, 30])],
    initializers,
    value_info=value_info,
)
model = helper.make_model(graph, ir_version=7, opset_imports=[helper.make_opsetid("", 13)])
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUT)
print(OUT)
