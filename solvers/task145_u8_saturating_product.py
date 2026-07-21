#!/usr/bin/env python3
"""Use saturating uint8 rectangle areas for task145.

The generated canvas has at most 400 cells, so at most one disjoint leaf can
have area above 255. Saturating such an area to 255 therefore preserves both
the minimum and maximum leaf identities.
"""

from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "task145_u8_saturating_product.onnx"
model = onnx.load(ROOT / "tmp_v93" / "task145.onnx")
nodes = []

for node in model.graph.node:
    if node.output == ["neg_width"]:
        node.op_type = "Sub"
        node.input[:] = ["twenty_u8", "lr_sum_u8"]
        node.output[:] = ["width_u8"]
        del node.attribute[:]
    elif node.output == ["neg_height"]:
        node.op_type = "Sub"
        node.input[:] = ["twenty_u8", "ud_sum_u8"]
        node.output[:] = ["height_u8"]
        del node.attribute[:]
    elif node.output == ["area"]:
        node.input[:] = ["width_u8", "height_u8"]
        node.output[:] = ["area_wrapped_u8"]
        nodes.extend([
            node,
            helper.make_node("Div", ["max_u8", "height_u8"], ["max_width_u8"]),
            helper.make_node("Greater", ["width_u8", "max_width_u8"], ["area_overflow"]),
            helper.make_node("Where", ["area_overflow", "max_u8", "area_wrapped_u8"], ["area"]),
        ])
        continue
    nodes.append(node)

model.graph.initializer.append(numpy_helper.from_array(np.array(255, np.uint8), "max_u8"))
used = {name for node in nodes for name in node.input}
kept = [item for item in model.graph.initializer if item.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUT)
print(OUT)
