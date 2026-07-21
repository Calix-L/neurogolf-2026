#!/usr/bin/env python3
"""Add the missing bottom-edge fallback to task365's first candidate."""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)
model = onnx.load(ROOT / "datasets/zealous9230_neurogolf7300/submission7300+" / "task365.onnx")
graph = model.graph

argmin_index = next(i for i, node in enumerate(graph.node) if "a_y_end_arg64" in node.output)
graph.node.insert(argmin_index + 2, helper.make_node(
    "ReduceMin", ["a_y_end_vals"], ["a_y_end_min"], keepdims=0,
    name="a_bottom_min"))
graph.node.insert(argmin_index + 3, helper.make_node(
    "Equal", ["a_y_end_min", "zero_u8"], ["a_y_end_found"],
    name="a_bottom_found"))
graph.node.insert(argmin_index + 4, helper.make_node(
    "Where", ["a_y_end_found", "a_y_end_arg", "ten_u8"], ["a_y_end_u8"],
    name="a_bottom_or_grid_end"))

for node in graph.node:
    for index, name in enumerate(node.input):
        if name == "a_y_end_arg" and node.name not in {"a_bottom_or_grid_end"}:
            node.input[index] = "a_y_end_u8"

onnx.checker.check_model(model, full_check=True)
target = HERE / "task365_bottom_boundary_repair.onnx"
onnx.save(model, target)
print(target)
