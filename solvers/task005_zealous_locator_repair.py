#!/usr/bin/env python3
"""Repair Zealous task005's template locator.

The source correlation summed encoded color labels (17..25), so a sparse
high-numbered clue could outrank the complete central sprite.  Count binary
occupancy instead and use one flattened 7x7 ArgMax so row/column coordinates
always come from the same winning window.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)
model = onnx.load(ROOT / "datasets/zealous9230_neurogolf7300/submission7300+" / "task005.onnx")
graph = model.graph

count_node = next(node for node in graph.node if "count_7" in node.output)
count_index = next(i for i, node in enumerate(graph.node) if node is count_node)
graph.initializer.extend([
    helper.make_tensor("one_count", TensorProto.UINT8, [], [1]),
    numpy_helper.from_array(np.array([49], dtype=np.int64), name="shape49"),
    helper.make_tensor("seven_i64", TensorProto.INT64, [], [7]),
])
graph.node.insert(count_index, helper.make_node(
    "Min", ["label_u8", "one_count"], ["occupancy_u8"], name="binary_occupancy"))
count_node.input[0] = "occupancy_u8"

remove_outputs = {
    "row_any_21", "col_any_22", "r0_raw_23", "r0_i32",
    "c0_raw_25", "c0_i32", "base_rc_i32",
}
for node in list(graph.node):
    if remove_outputs.intersection(node.output):
        graph.node.remove(node)

count_index = next(i for i, node in enumerate(graph.node) if "count_7" in node.output)
replacement = [
    helper.make_node("Reshape", ["count_7", "shape49"], ["count_flat"], name="flatten_scores"),
    helper.make_node("ArgMax", ["count_flat"], ["best_flat"], axis=0, keepdims=1,
                     name="global_best_window"),
    helper.make_node("Div", ["best_flat", "seven_i64"], ["r0_i64"], name="best_row"),
    helper.make_node("Mod", ["best_flat", "seven_i64"], ["c0_i64"], name="best_col"),
    helper.make_node("Cast", ["r0_i64"], ["r0_i32"], to=TensorProto.INT32,
                     name="best_row_i32"),
    helper.make_node("Cast", ["c0_i64"], ["c0_i32"], to=TensorProto.INT32,
                     name="best_col_i32"),
    helper.make_node("Concat", ["r0_i32", "c0_i32"], ["base_rc_i32"], axis=0,
                     name="best_window_origin"),
]
for offset, node in enumerate(replacement, 1):
    graph.node.insert(count_index + offset, node)

for value in list(graph.value_info):
    if value.name in remove_outputs:
        graph.value_info.remove(value)
onnx.checker.check_model(model, full_check=True)
target = HERE / "task005_zealous_locator_repair.onnx"
onnx.save(model, target)
print(target)
