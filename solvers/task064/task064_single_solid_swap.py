"""Validate only task064's count-selected color, swapping on non-solidity."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).resolve().parent / "task064_dynamic_pool.onnx"
OUTPUT = Path(__file__).resolve().parent / "task064_single_solid_swap.onnx"


model = onnx.load(SOURCE)
tail = list(model.graph.node)[8:]
nodes = [
    helper.make_node("ReduceSum", ["input", "ax23"], ["counts"], keepdims=1),
    helper.make_node("ArgMax", ["counts"], ["bg_idx"], axis=1, keepdims=1),
    helper.make_node("ScatterElements", ["counts", "bg_idx", "zerof"],
                     ["nonbg_counts"], axis=1),
    helper.make_node("ArgMax", ["nonbg_counts"], ["raw_box_idx"], axis=1, keepdims=1),
    helper.make_node("Greater", ["nonbg_counts", "zerof"], ["nonbg_present"]),
    helper.make_node("ScatterElements", ["nonbg_present", "raw_box_idx", "bfalse"],
                     ["raw_marker_ch"], axis=1),
    helper.make_node("Cast", ["raw_marker_ch"], ["raw_marker_u8"],
                     to=TensorProto.UINT8),
    helper.make_node("ArgMax", ["raw_marker_u8"], ["raw_marker_idx"], axis=1,
                     keepdims=1),
    helper.make_node("OneHot", ["raw_box_idx", "depth", "oh_values"],
                     ["raw_box_oh5"], axis=-1),
    helper.make_node("Reshape", ["raw_box_oh5", "shape_b10"], ["raw_box_oh"]),
    helper.make_node("Einsum", ["input", "raw_box_oh"], ["box_rows"],
                     equation="bchw,bc->bh"),
    helper.make_node("Einsum", ["input", "raw_box_oh"], ["box_cols"],
                     equation="bchw,bc->bw"),
    helper.make_node("Greater", ["box_rows", "zero_scalar"], ["box_rows_b"]),
    helper.make_node("Greater", ["box_cols", "zero_scalar"], ["box_cols_b"]),
    helper.make_node("Cast", ["box_rows_b"], ["box_rows_h"], to=TensorProto.FLOAT16),
    helper.make_node("Cast", ["box_cols_b"], ["box_cols_h"], to=TensorProto.FLOAT16),
    helper.make_node("ReduceSum", ["box_rows_h", "axis1"], ["box_nrows"], keepdims=0),
    helper.make_node("ReduceSum", ["box_cols_h", "axis1"], ["box_ncols"], keepdims=0),
    helper.make_node("Mul", ["box_nrows", "box_ncols"], ["box_area"]),
    helper.make_node("Einsum", ["nonbg_counts", "raw_box_oh"], ["raw_box_count"],
                     equation="bcij,bc->"),
    helper.make_node("Cast", ["raw_box_count"], ["raw_box_count_h"],
                     to=TensorProto.FLOAT16),
    helper.make_node("Equal", ["raw_box_count_h", "box_area"], ["raw_is_solid"]),
    helper.make_node("Where", ["raw_is_solid", "raw_box_idx", "raw_marker_idx"],
                     ["box_idx"]),
    helper.make_node("Where", ["raw_is_solid", "raw_marker_idx", "raw_box_idx"],
                     ["marker_idx"]),
    helper.make_node("OneHot", ["marker_idx", "depth", "oh_values"],
                     ["marker_oh5"], axis=-1),
    helper.make_node("Reshape", ["marker_oh5", "shape_w"], ["marker_ohf"]),
    helper.make_node("ScatterElements", ["marker_ohf", "box_idx", "twof"],
                     ["fg_w"], axis=1),
]
del model.graph.node[:]
model.graph.node.extend(nodes + tail)

used = {name for node in model.graph.node for name in node.input}
kept = [item for item in model.graph.initializer if item.name in used]
kept.extend([
    numpy_helper.from_array(np.array(10, dtype=np.int64), name="depth"),
    numpy_helper.from_array(np.array([0.0, 1.0], dtype=np.float32), name="oh_values"),
    numpy_helper.from_array(np.array([1, 10], dtype=np.int64), name="shape_b10"),
    numpy_helper.from_array(np.array([1, 10, 1, 1], dtype=np.int64), name="shape_w"),
    numpy_helper.from_array(np.array([1], dtype=np.int64), name="axis1"),
    numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="zero_scalar"),
])
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
