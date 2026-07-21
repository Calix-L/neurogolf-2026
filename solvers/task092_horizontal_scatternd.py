#!/usr/bin/env python3
"""Replace task092's broadcast row indices with compact ScatterND triples."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
model = onnx.load(ROOT / "tmp_v87" / "task092.onnx")
graph = model.graph
del graph.value_info[:]

old_cast = next(node for node in graph.node if "safe_name_66" in node.output)
old_expand = next(node for node in graph.node if "safe_name_67" in node.output)
old_scatter = next(node for node in graph.node if "safe_name_69" in node.output)
insert_at = list(graph.node).index(old_cast)
graph.node.remove(old_cast)
graph.node.remove(old_expand)
graph.node.remove(old_scatter)

replacement = [
    helper.make_node("Cast", ["safe_name_65"], ["h_row_i64"],
                     to=TensorProto.INT64, name="h_row_to_i64"),
    helper.make_node("Sub", ["h_row_i64", "h_row_i64"], ["h_zero_i64"],
                     name="h_zero"),
    helper.make_node("Concat", ["h_zero_i64", "h_zero_i64", "h_row_i64"],
                     ["h_indices"], axis=3, name="h_index_triples"),
]
for offset, node in enumerate(replacement):
    graph.node.insert(insert_at + offset, node)

# safe_name_68 (the [1,1,5,30] updates) remains immediately after the new
# index construction. Insert ScatterND after that Where.
updates_index = next(index for index, node in enumerate(graph.node)
                     if "safe_name_68" in node.output)
graph.node.insert(updates_index + 1, helper.make_node(
    "ScatterND", ["safe_name_21", "h_indices", "safe_name_68"],
    ["safe_name_69"], reduction="max", name="h_scatter_nd",
))

onnx.checker.check_model(model, full_check=True)
target = Path(__file__).resolve().parent / "task092_horizontal_scatternd.onnx"
onnx.save(model, target)
print(target)
