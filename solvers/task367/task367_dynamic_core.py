#!/usr/bin/env python3
"""task367: run all detector/flood tensors only on the true HxW domain."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v319_safe080_table" / "task367.onnx"
OUT = Path(__file__).with_name("task367_dynamic_core.onnx")

model = onnx.load(SRC)
old = list(model.graph.node)
nodes = old[:3]

# v_u8 is a two-channel background/gray one-hot field.  Every real grid cell
# has exactly one set bit and every padded cell has none, so last nonzero row
# and column recover the exact generated dimensions.
nodes.extend([
    helper.make_node("ReduceMax", ["v_u8", "extent_row_axes"], ["row_live"],
                     keepdims=0, name="row_live"),
    helper.make_node("ReduceMax", ["v_u8", "extent_col_axes"], ["col_live"],
                     keepdims=0, name="col_live"),
    helper.make_node("ArgMax", ["row_live"], ["h_last"], axis=1, keepdims=0,
                     select_last_index=1, name="h_last"),
    helper.make_node("ArgMax", ["col_live"], ["w_last"], axis=1, keepdims=0,
                     select_last_index=1, name="w_last"),
    helper.make_node("Add", ["h_last", "one_i64_dynamic"], ["height"],
                     name="height"),
    helper.make_node("Add", ["w_last", "one_i64_dynamic"], ["width"],
                     name="width"),
    helper.make_node("Concat", ["height", "width"], ["core_ends"], axis=0,
                     name="core_ends"),
    helper.make_node(
        "Slice", ["v_u8", "core_starts", "core_ends", "core_axes"],
        ["v_core"], name="v_core",
    ),
])

# Preserve the established detector and five exact constrained dilations, but
# feed their shared input from the true domain.
for node in old[3:19]:
    copied = onnx.NodeProto()
    copied.CopyFrom(node)
    copied.input[:] = ["v_core" if value == "v_u8" else value
                       for value in copied.input]
    nodes.append(copied)

nodes.extend([
    helper.make_node("Sub", ["thirty_i64", "height"], ["pad_h"], name="pad_h"),
    helper.make_node("Sub", ["thirty_i64", "width"], ["pad_w"], name="pad_w"),
    helper.make_node("Concat", ["zero_pad_begin", "pad_h", "pad_w"],
                     ["dynamic_pads"], axis=0, name="dynamic_pads"),
    helper.make_node("Pad", ["v_fill", "dynamic_pads", "", "core_axes"],
                     ["v_pad"], mode="constant", name="v_pad"),
    old[20],
])

initializers = list(model.graph.initializer)
initializers.extend([
    numpy_helper.from_array(np.array([1, 3], np.int64), "extent_row_axes"),
    numpy_helper.from_array(np.array([1, 2], np.int64), "extent_col_axes"),
    numpy_helper.from_array(np.array(1, np.int64), "one_i64_dynamic"),
    numpy_helper.from_array(np.array([0, 0], np.int64), "core_starts"),
    numpy_helper.from_array(np.array([2, 3], np.int64), "core_axes"),
    numpy_helper.from_array(np.array(30, np.int64), "thirty_i64"),
    numpy_helper.from_array(np.array([0, 0], np.int64), "zero_pad_begin"),
])

used = {value for node in nodes for value in node.input if value}
initializers = [item for item in initializers if item.name in used]
del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.initializer[:]
model.graph.initializer.extend(initializers)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
