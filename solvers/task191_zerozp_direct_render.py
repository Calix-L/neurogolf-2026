#!/usr/bin/env python3
"""task191: direct 23->30 renderer using the background-relative feature code."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v319_safe080_table" / "task191.onnx"
OUT = Path(__file__).with_name("task191_zerozp_direct_render.onnx")

model = onnx.load(SRC)
old = list(model.graph.node)

# Current raw feature codes are:
#   class       yellow  paint
#   background     0      1
#   blue           0      0
#   yellow         2      1
# Relative to input zero point 1 these become (-1,0), (-1,-1), and
# (1,0).  Three zero-bias hyperplanes decode the required output channels:
# background=(-yellow+paint), blue=(-paint), yellow=(yellow).
nodes = old[:47]
nodes.extend([
    helper.make_node("Concat", ["yellow", "paint_u8_q"], ["render_features"],
                     axis=1, name="render_features"),
    helper.make_node(
        "QLinearConv",
        ["render_features", "task191_q_scale", "zp1_u8",
         "render_weights", "task191_q_scale", "task191_zero_i8",
         "task191_q_scale", "task191_zero_u8"],
        ["output"], kernel_shape=[1, 1], pads=[0, 0, 7, 7],
        name="zerozp_direct_render",
    ),
])

weights = np.zeros((10, 2, 1, 1), dtype=np.int8)
weights[0, :, 0, 0] = [-1, 1]
weights[1, :, 0, 0] = [0, -1]
weights[4, :, 0, 0] = [1, 0]

used = {name for node in nodes for name in node.input if name}
initializers = [item for item in model.graph.initializer if item.name in used]
initializers.append(numpy_helper.from_array(weights, "render_weights"))

del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.initializer[:]
model.graph.initializer.extend(initializers)
del model.graph.value_info[:]
del model.graph.output[:]
model.graph.output.extend([
    helper.make_tensor_value_info("output", TensorProto.UINT8, [1, 10, 30, 30])
])
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
