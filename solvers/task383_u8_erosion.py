#!/usr/bin/env python3
"""Run task383's shifted binary erosion in bool."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)
model = onnx.load(ROOT / "tmp_v98" / "task383.onnx")
graph = model.graph

graph.initializer.append(numpy_helper.from_array(
    np.zeros((1, 2, 1), dtype=np.bool_), name="zeros2_bool"))

# Cast the already-binary row/column occupancy vectors once.
br_index = next(i for i, node in enumerate(graph.node) if "br" in node.output)
bc_index = next(i for i, node in enumerate(graph.node) if "bc" in node.output)
graph.node.insert(br_index + 1, helper.make_node(
    "Cast", ["br"], ["br_bool"], to=TensorProto.BOOL, name="row_occ_bool"))
# Recompute after insertion.
bc_index = next(i for i, node in enumerate(graph.node) if "bc" in node.output)
graph.node.insert(bc_index + 1, helper.make_node(
    "Cast", ["bc"], ["bc_bool"], to=TensorProto.BOOL, name="col_occ_bool"))

for node in graph.node:
    for index, name in enumerate(node.input):
        if node.op_type == "Slice" and name == "br": node.input[index] = "br_bool"
        if node.op_type == "Slice" and name == "bc": node.input[index] = "bc_bool"
        if node.op_type == "Concat" and name == "zeros2": node.input[index] = "zeros2_bool"

for node in graph.node:
    if node.op_type == "Mul" and node.output[0] in {"ebr_m", "ebc_m"}:
        node.op_type = "And"

# The two Concat results are bool; cast only their compact 30-element outputs
# back to float for the downstream Einsums and feature concatenations.
ebr_concat = next(node for node in graph.node if "ebr" in node.output)
ebc_concat = next(node for node in graph.node if "ebc" in node.output)
ebr_concat.output[0] = "ebr_bool"
ebc_concat.output[0] = "ebc_bool"
ebr_pos = next(i for i, node in enumerate(graph.node) if node is ebr_concat)
graph.node.insert(ebr_pos + 1, helper.make_node(
    "Cast", ["ebr_bool"], ["ebr"], to=TensorProto.FLOAT, name="row_erode_float"))
ebc_pos = next(i for i, node in enumerate(graph.node) if node is ebc_concat)
graph.node.insert(ebc_pos + 1, helper.make_node(
    "Cast", ["ebc_bool"], ["ebc"], to=TensorProto.FLOAT, name="col_erode_float"))

bool_names = {"ebr_a", "ebr_b", "ebr_m", "ebc_a", "ebc_b", "ebc_m"}
for value in graph.value_info:
    if value.name in bool_names:
        value.type.tensor_type.elem_type = TensorProto.BOOL
# Old ebr/ebc metadata still correctly describes the new Cast outputs.

used = {name for node in graph.node for name in node.input}
for tensor in list(graph.initializer):
    if tensor.name not in used:
        graph.initializer.remove(tensor)

onnx.checker.check_model(model, full_check=True)
target = HERE / "task383_bool_erosion.onnx"
onnx.save(model, target)
print(target)
