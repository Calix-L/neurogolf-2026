#!/usr/bin/env python3
"""Encode hidden/visible color classes as adjacent scalar ranges."""

from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)
m = onnx.load(ROOT / "tmp_v89" / "task076.onnx")
g = m.graph

def init(name):
    return next(x for x in g.initializer if x.name == name)

# Scalar codes: original 0,1,2,3,4 -> 2,0,3,1,4.  This preserves exact
# colors but makes hidden colors <2 and visible colors >2.
w = np.zeros((1, 10, 2, 2), np.float32)
mapped = [2, 0, 3, 1, 4, 5, 6, 7, 8, 9]
for c, code in enumerate(mapped):
    w[0, c, 0, 0] = code - 5
idx = list(g.initializer).index(init("color15_kernel"))
del g.initializer[idx]
g.initializer.insert(idx, numpy_helper.from_array(w, "color15_kernel"))
idx = list(g.initializer).index(init("board_bias"))
del g.initializer[idx]
g.initializer.insert(idx, numpy_helper.from_array(np.array([5], np.float32), "board_bias"))
g.initializer.append(numpy_helper.from_array(np.array(5, np.uint8), "five_u8_remap"))

# Replace six equality/or nodes with two threshold comparisons plus the one
# red equality still needed to identify target anchors.
for node in list(g.node[2:8]):
    g.node.remove(node)
new = [
    helper.make_node("Greater", ["board_code", "two_u8"], ["visible_low"], name="visible_low"),
    helper.make_node("Less", ["board_code", "five_u8_remap"], ["visible_high"], name="visible_high"),
    helper.make_node("And", ["visible_low", "visible_high"], ["all_mask"], name="visible_mask"),
    helper.make_node("Less", ["board_code", "two_u8"], ["source_seed"], name="hidden_mask"),
    helper.make_node("Equal", ["board_code", "three_u8"], ["input_ch2"], name="red_mask"),
]
for i, node in enumerate(new, 2):
    g.node.insert(i, node)

# Red is scalar code 3 under the remapping.
for node in g.node:
    if node.output and node.output[0] == "source_red_mask":
        node.input[1] = "three_u8"

# Decode remapped scalar codes directly in the final one-hot comparison.
iota = numpy_helper.to_array(init("iota_u8")).copy()
iota[0, 0, 0, 0] = 2
iota[0, 1, 0, 0] = 0
iota[0, 2, 0, 0] = 3
iota[0, 3, 0, 0] = 1
iota[0, 4, 0, 0] = 4
idx = list(g.initializer).index(init("iota_u8"))
del g.initializer[idx]
g.initializer.insert(idx, numpy_helper.from_array(iota, "iota_u8"))

used = {x for n in g.node for x in n.input}
for value in list(g.initializer):
    if value.name not in used:
        g.initializer.remove(value)

onnx.checker.check_model(m, full_check=True)
target = HERE / "task076_remap.onnx"
onnx.save(m, target)
print(target)
