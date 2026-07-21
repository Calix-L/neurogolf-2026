#!/usr/bin/env python3
"""Fuse task089 red-marker classification into two signed QLinearConv stencils."""
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


root = Path(__file__).resolve().parents[1]
m = onnx.load(root / "tmp_v119" / "task089.onnx")
g = m.graph

# Make red the largest code so a signed affine stencil can separate it from
# every body/green pixel.  Both marker codes remain multiples of 15, so the
# existing template marker-clearing logic remains valid.
for init in g.initializer:
    if init.name in {"w_color", "classes"}:
        a = numpy_helper.to_array(init).copy()
        a.reshape(-1)[2], a.reshape(-1)[3] = a.reshape(-1)[3], a.reshape(-1)[2]
        init.CopyFrom(numpy_helper.from_array(a, init.name))

def add(name, arr):
    g.initializer.append(numpy_helper.from_array(np.asarray(arr), name))

add("red_state_w_zp", np.array(0, np.int8))
add("red_state_x_scale", np.array(1.0 / 255.0, np.float32))

wa = np.ones((1, 1, 3, 3), np.int8)
wa[0, 0, 1, 1] = 8
wm = -np.ones((1, 1, 3, 3), np.int8)
wm[0, 0, 1, 1] = 8
add("red_anchor_w", wa)
add("red_marker_w", wm)
add("red_anchor_bias", np.array([-240], np.int32))
add("red_marker_bias", np.array([-239], np.int32))

# Remove the old red mask/anchor/copy chain.  Green becomes the odd marker.
for n in list(g.node):
    if n.output and n.output[0] in {"is2", "anchor2", "markers2"}:
        g.node.remove(n)
for n in g.node:
    if n.output and n.output[0] == "is3":
        assert n.op_type == "Div"
        n.op_type = "Mod"
        n.input[1] = "c2"

anchor = helper.make_node(
    "QLinearConv",
    ["L", "qs", "zp", "red_anchor_w", "qs",
     "red_state_w_zp", "red_state_x_scale", "zp",
     "red_anchor_bias"],
    ["anchor2"], pads=[1, 1, 1, 1], name="direct_red_complete")
markers = helper.make_node(
    "QLinearConv",
    ["L", "qs", "zp", "red_marker_w", "qs",
     "red_state_w_zp", "red_state_x_scale", "zp",
     "red_marker_bias"],
    ["markers2"], pads=[1, 1, 1, 1], name="direct_red_isolated")

# Insert after L has been materialized and before its consumers.
at = next(i for i, n in enumerate(g.node) if n.output and n.output[0] == "ring")
g.node.insert(at, anchor)
g.node.insert(at + 1, markers)

# The two new maps encode logical one as 255.
for n in g.node:
    if n.op_type == "QLinearConv" and n.input and n.input[0] in {"anchor2", "markers2"}:
        n.input[1] = "red_state_x_scale"

used = {x for n in g.node for x in n.input if x}
for x in list(g.initializer):
    if x.name not in used:
        g.initializer.remove(x)
del g.value_info[:]
m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
onnx.checker.check_model(m, full_check=True)
dst = Path(__file__).resolve().parent / "task089_direct_red_state.onnx"
onnx.save(m, dst)
print(dst)
