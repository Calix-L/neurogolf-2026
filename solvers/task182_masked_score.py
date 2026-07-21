#!/usr/bin/env python3
"""Fuse task182's dilation threshold and color-1 conjunction.

Multiplying the uint8 dilated score by the existing 0/1 color-1 mask before
thresholding is exactly equivalent because the threshold is strictly positive.
It removes one full 20x20 boolean state tensor.
"""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)
model = onnx.load(ROOT / "tmp_v94" / "task182.onnx")
graph = model.graph

dil_cmp = next(node for node in graph.node if "dil_b" in node.output)
conjunction = next(node for node in graph.node if "recolor_b" in node.output)
insert_at = next(index for index, node in enumerate(graph.node) if node is dil_cmp)
graph.node.remove(dil_cmp)
graph.node.remove(conjunction)
graph.node.insert(insert_at, helper.make_node(
    "Mul", ["score_dil", "c1_u8"], ["score_on_color1"],
    name="mask_dilated_score"))
graph.node.insert(insert_at + 1, helper.make_node(
    "GreaterOrEqual", ["score_on_color1", "thr_u8"], ["recolor_b"],
    name="threshold_masked_score"))

onnx.checker.check_model(model, full_check=True)
target = HERE / "task182_masked_score.onnx"
onnx.save(model, target)
print(target)
