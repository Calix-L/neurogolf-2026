#!/usr/bin/env python3
"""Fuse task379 cyan dilation and center subtraction into a ring QConv."""

from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v282_exact_rolling" / "task379.onnx"
OUT = Path(__file__).with_name("task379_ringconv.onnx")

model = onnx.load(SRC)
old = list(model.graph.node)
assert old[42].output[0] == "gate8"
assert old[55].output[0] == "lab_gate"
assert old[56].output[0] == "lab_canonical"

ring = np.ones((1, 1, 3, 3), np.uint8)
ring[0, 0, 1, 1] = 0
model.graph.initializer.extend([
    numpy_helper.from_array(ring, "ring_kernel_u8"),
    numpy_helper.from_array(np.asarray(1, np.float32), "one_f32"),
])
nodes = []
for i, node in enumerate(old):
    if i == 42:
        nodes.append(helper.make_node(
            "QLinearConv",
            ["cent8", "one_f32", "u0", "ring_kernel_u8", "one_f32",
             "u0", "one_f32", "u0"],
            ["ring8"], pads=[1, 1, 1, 1], name="ring8"))
    elif i == 55:
        inputs = ["ring8" if x == "gate8" else x for x in node.input]
        nodes.append(helper.make_node("Max", inputs, ["lab_canonical"],
                                      name="lab_canonical"))
    elif i == 56:
        continue
    else:
        nodes.append(node)
del model.graph.node[:]
model.graph.node.extend(nodes)
used = {x for n in nodes for x in n.input if x}
kept = [x for x in model.graph.initializer if x.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
