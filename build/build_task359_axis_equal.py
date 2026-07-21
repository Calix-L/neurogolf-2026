#!/usr/bin/env python3
"""Replace task359's full spatial selected-color tensor with two narrow axes."""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "tmp_v252_exact_rolling/task359.onnx"
OUT = ROOT / "solvers_agent_task359_axis_equal/task359_axis_equal.onnx"


model = onnx.load(SRC)
nodes = list(model.graph.node)
# Preserve the two ReduceSum, two ArgMax, two scalar coherence Einsums and vert.
keep_outputs = {"col_counts", "row_counts", "col_arg_i", "row_arg_i", "pc", "pr", "vert"}
prefix = [node for node in nodes if any(out in keep_outputs for out in node.output)]

prefix.extend([
    # ArgMax emits int64.  Gather maps background/tie index 0 to two distinct
    # sentinels, so the doubly padded quadrant can never compare equal.
    helper.make_node("Gather", ["col_lut", "col_arg_i"], ["col_term"], axis=0),
    helper.make_node("Gather", ["row_lut", "row_arg_i"], ["row_term"], axis=0),
    helper.make_node("Greater", ["col_arg_i", "zero_i64"], ["col_pres"]),
    helper.make_node("Greater", ["row_arg_i", "zero_i64"], ["row_pres"]),
    # lhs [1,10,H,1]: vertical => channel id on valid rows; otherwise row mode.
    helper.make_node("And", ["vert", "row_pres"], ["use_color_lhs"]),
    helper.make_node("Where", ["use_color_lhs", "color_ids", "row_term"], ["lhs"]),
    # rhs [1,10,1,W]: horizontal => channel id on valid columns; otherwise col mode.
    helper.make_node("Not", ["vert"], ["horiz"]),
    helper.make_node("And", ["horiz", "col_pres"], ["use_color_rhs"]),
    helper.make_node("Where", ["use_color_rhs", "color_ids", "col_term"], ["rhs"]),
    # Broadcasting occurs only in the graph output, which is excluded from cost.
    helper.make_node("Equal", ["lhs", "rhs"], ["output"]),
])

del model.graph.node[:]
model.graph.node.extend(prefix)
del model.graph.initializer[:]
model.graph.initializer.extend([
    numpy_helper.from_array(np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "color_ids"),
    numpy_helper.from_array(np.array([254, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.uint8), "col_lut"),
    numpy_helper.from_array(np.array([253, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.uint8), "row_lut"),
    numpy_helper.from_array(np.array(0, dtype=np.int64), "zero_i64"),
])
del model.graph.value_info[:]
model.ir_version = min(model.ir_version, 7)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUT)
print(OUT)
