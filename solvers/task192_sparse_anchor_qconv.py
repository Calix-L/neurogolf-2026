#!/usr/bin/env python3
"""Render task192 from sparse colored-core anchors with one QLinearConv."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v282_exact_rolling" / "task192.onnx"
OUTPUT = HERE / "task192_sparse_anchor_qconv.onnx"

model = onnx.load(SOURCE)
old = {node.output[0]: node for node in model.graph.node}

# ``erodeb`` marks the top-left anchor of each 2x2 colored core.  Store the
# zero-based dominant color only at those sparse anchors.  A 2x2 all-one
# convolution expands every anchor back to its box; bias 1 simultaneously
# encodes untouched background as color code 1.
anchor = helper.make_node(
    "Where", ["erodeb", "domu", "zero_u8"], ["core_anchor_u8"]
)
render = helper.make_node(
    "QLinearConv",
    ["core_anchor_u8", "unit_scale", "zero_u8",
     "render_w_u8", "unit_scale", "zero_u8",
     "unit_scale", "zero_u8", "render_bias_i32"],
    ["idx30"],
    kernel_shape=[2, 2], pads=[1, 1, 11, 11], strides=[1, 1],
)
nodes = [
    old["s"], old["erodeb"], old["cntm"], old["domi"], old["domu"],
    anchor, render, old["output"],
]
del model.graph.node[:]
model.graph.node.extend(nodes)
model.graph.initializer.extend([
    numpy_helper.from_array(np.asarray(0, dtype=np.uint8), "zero_u8"),
    numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), "unit_scale"),
    numpy_helper.from_array(np.ones((1, 1, 2, 2), dtype=np.uint8), "render_w_u8"),
    numpy_helper.from_array(np.asarray([1], dtype=np.int32), "render_bias_i32"),
])
used = {name for node in nodes for name in node.input if name}
kept = [value for value in model.graph.initializer if value.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
HERE.mkdir(exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
