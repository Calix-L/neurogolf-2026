#!/usr/bin/env python3
"""Extend task050's directional coding radius to the generator maximum."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)
model = onnx.load(ROOT / "datasets/zealous9230_neurogolf7300/submission7300+" / "task050.onnx")
graph = model.graph

line = np.array([1] * 14 + [0] + [-2] * 14, dtype=np.int8)
for name, shape in (("wh", (1, 1, 1, 29)), ("wv", (1, 1, 29, 1))):
    old = next(t for t in graph.initializer if t.name == name)
    graph.initializer.remove(old)
    graph.initializer.append(numpy_helper.from_array(line.reshape(shape), name=name))

horizontal = next(node for node in graph.node if "hcode" in node.output)
vertical = next(node for node in graph.node if "vcode" in node.output)
for node, kernel in ((horizontal, [1, 29]), (vertical, [29, 1])):
    for attribute in node.attribute:
        if attribute.name == "kernel_shape": attribute.ints[:] = kernel
        if attribute.name == "pads": attribute.ints[:] = [0, 14, 0, 14] if kernel[0] == 1 else [14, 0, 14, 0]

onnx.checker.check_model(model, full_check=True)
target = HERE / "task050_zealous_radius14.onnx"
onnx.save(model, target)
print(target)
