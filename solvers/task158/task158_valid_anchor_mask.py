#!/usr/bin/env python3
"""Mask task158 anchor scores outside the real input grid."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)
model = onnx.load(ROOT / "datasets/zealous9230_neurogolf7300/submission7300+" / "task158.onnx")
graph = model.graph

# A top-left-only 2x2 dilated Conv matches lab_f's 25x24 coordinate crop while
# summing all one-hot channels.  It is 1 exactly inside the real grid and 0 in
# the zero-padded competition canvas.
valid_w = np.zeros((1, 10, 8, 9), dtype=np.float32)
valid_w[0, :, 0, 0] = 1
valid_w[0, :, 2, 2] = 1
graph.initializer.append(numpy_helper.from_array(valid_w, name="valid_w"))
graph.initializer.append(numpy_helper.from_array(np.array(1, dtype=np.float32), name="valid_zero"))
kcand_index = next(i for i, node in enumerate(graph.node) if "kcand" in node.output)
nodes = [
    helper.make_node("Conv", ["input", "valid_w"], ["valid_f"],
                     kernel_shape=[8, 9], name="valid_grid_crop"),
    helper.make_node("Greater", ["valid_f", "valid_zero"], ["valid_b"],
                     name="inside_real_grid"),
    helper.make_node("Where", ["valid_b", "kcand", "z0"], ["kcand_valid"],
                     name="mask_anchor_scores"),
]
for offset, node in enumerate(nodes, 1):
    graph.node.insert(kcand_index + offset, node)
for node in graph.node:
    if node.name == "mask_anchor_scores":
        continue
    for index, name in enumerate(node.input):
        if name == "kcand":
            node.input[index] = "kcand_valid"

onnx.checker.check_model(model, full_check=True)
target = HERE / "task158_valid_anchor_mask.onnx"
onnx.save(model, target)
print(target)
