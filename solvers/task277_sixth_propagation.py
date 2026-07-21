#!/usr/bin/env python3
"""Complete task277 component labels with one barrier-respecting extra step."""

from pathlib import Path
import onnx
from onnx import helper

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
model = onnx.load(ROOT / "datasets/zealous9230_neurogolf7300/submission7300+" / "task277.onnx")
graph = model.graph

reshape_index = next(i for i, node in enumerate(graph.node) if "L_flat_u8" in node.output)
graph.node.insert(reshape_index, helper.make_node(
    "MaxPool", ["L5"], ["P5"], kernel_shape=[3, 3], pads=[1, 1, 1, 1],
    strides=[1, 1], name="propagate6"))
graph.node.insert(reshape_index + 1, helper.make_node(
    "Where", ["fg", "P5", "zero_u8"], ["L6"], name="clip6"))
reshape = next(node for node in graph.node if "L_flat_u8" in node.output)
reshape.input[0] = "L6"

onnx.checker.check_model(model, full_check=True)
target = HERE / "task277_sixth_propagation.onnx"
onnx.save(model, target)
print(target)
