#!/usr/bin/env python3
"""task367 experiment: fuse the first two flood radii before masking."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v319_safe080_table" / "task367.onnx"
OUT = Path(__file__).with_name("task367_first_radius2.onnx")

model = onnx.load(SRC)
nodes = []
for index, node in enumerate(model.graph.node):
    if index in {16, 17}:
        continue
    copied = onnx.NodeProto()
    copied.CopyFrom(node)
    if index == 9:
        for attr in copied.attribute:
            if attr.name == "kernel_shape":
                attr.ints[:] = [5, 5]
            elif attr.name == "pads":
                attr.ints[:] = [2, 2, 2, 2]
    if index == 18:
        copied.input[0] = "r4c"
    nodes.append(copied)

del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
