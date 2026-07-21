"""Recover sparse vertical cutlines missed by task105's adjacency threshold."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/zealous9230_neurogolf7300/submission7300+" / "task105.onnx"
OUTPUT = Path(__file__).resolve().parent / "task105_controlled_fallback_vertical.onnx"


model = onnx.load(SOURCE)
nodes = list(model.graph.node)
# The original right-edge probe required vertical adjacency and could miss a
# sparsely visible border.  Any visible blue pixel in a column is sufficient
# for the bounding box, so drive the existing last-index ArgMax from a plain
# column maximum.
last_index = next(i for i, node in enumerate(nodes)
                  if node.output and node.output[0] == "col_last_idx")
col_visible = helper.make_node("ReduceMax", ["one_crop", "fallback_axis2"],
                               ["col_visible_max"], keepdims=1)
nodes[last_index].input[0] = "col_visible_max"
nodes[last_index:last_index] = [col_visible]

# Likewise, the frame's top and bottom are the first/last rows containing any
# visible pixel.  They must not depend on whether those pixels survived the
# cutline-seed subtraction.
first_row_index = next(i for i, node in enumerate(nodes)
                       if node.output and node.output[0] == "row_first_idx")
row_visible = helper.make_node("ReduceMax", ["one_crop", "fallback_axis3"],
                               ["row_visible_max"], keepdims=1)
for node in nodes:
    if node.output and node.output[0] in {"row_first_idx", "row_last_idx"}:
        node.input[0] = "row_visible_max"
        for attribute in node.attribute:
            if attribute.name == "axis":
                attribute.i = 2
nodes[first_row_index:first_row_index] = [row_visible]
insert_at = next(i for i, node in enumerate(nodes)
                 if node.output and node.output[0] == "h_nonempty") + 1

# If more than one row contains pixels after removing the already-detected
# vertical seeds, the residual cannot be a horizontal cutline.  Treat it as a
# sparse vertical cutline and select the interior column with the most visible
# blue pixels.
fallback = [
    helper.make_node("Equal", ["h_extra_count", "one"], ["h_single_b"]),
    helper.make_node("Cast", ["h_single_b"], ["h_extra_f"],
                     to=onnx.TensorProto.FLOAT),
    helper.make_node("ReduceSum", ["h_extra_f", "fallback_axis3"],
                     ["extra_row_count"], keepdims=1),
    helper.make_node("Greater", ["extra_row_count", "one"],
                     ["fallback_needed"]),
    helper.make_node("ReduceSum", ["one_crop", "fallback_axis2"],
                     ["visible_col_count"], keepdims=1),
    helper.make_node("Not", ["col_last_b"], ["not_last_col"]),
    helper.make_node("Greater", ["col_pos", "fallback_zero_i64"],
                     ["after_left_col"]),
    helper.make_node("And", ["not_last_col", "after_left_col"],
                     ["interior_col"]),
    helper.make_node("Where", ["interior_col", "visible_col_count", "zero"],
                     ["interior_col_score"]),
    helper.make_node("ArgMax", ["interior_col_score"], ["fallback_col_i"],
                     axis=3, keepdims=1),
    helper.make_node("Equal", ["col_pos", "fallback_col_i"], ["fallback_col_b"]),
    helper.make_node("And", ["fallback_col_b", "fallback_needed"],
                     ["fallback_seed_b"]),
    helper.make_node("Or", ["v_seed_b", "fallback_seed_b"], ["v_seed2_b"]),
    helper.make_node("Where", ["v_seed2_b", "zero", "one"], ["not_v_seed2"]),
]
recount = deepcopy(next(node for node in nodes if node.output[0] == "h_extra_count"))
recount.input[1] = "not_v_seed2"
recount.output[0] = "h_extra_count2"
fallback.extend([
    recount,
    helper.make_node("GreaterOrEqual", ["h_extra_count2", "one"], ["h_extra2_b"]),
    helper.make_node("Cast", ["h_extra2_b"], ["h_nonempty2"],
                     to=onnx.TensorProto.UINT8),
])
nodes[insert_at:insert_at] = fallback
for node in nodes:
    if node.output and node.output[0] == "row_score":
        node.input[1] = "h_extra_count2"
    if node.output and node.output[0] == "col_inside_score":
        node.input[0] = "v_seed2_b"
del model.graph.node[:]
model.graph.node.extend(nodes)

model.graph.initializer.extend([
    numpy_helper.from_array(np.array([3], dtype=np.int64), name="fallback_axis3"),
    numpy_helper.from_array(np.array([2], dtype=np.int64), name="fallback_axis2"),
    numpy_helper.from_array(np.array(0, dtype=np.int64), name="fallback_zero_i64"),
])
del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
