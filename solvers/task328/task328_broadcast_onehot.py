#!/usr/bin/env python3
"""Compact task328 scalar views and dynamic last-index mask."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v174_followup" / "task328.onnx"
OUTPUT = Path(__file__).resolve().parent / "task328_broadcast_onehot.onnx"

model = onnx.load(SOURCE)
view_sources = {
    "S4": "S_u8s",
    "TL_c": "TL_ca",
    "TR_c": "TR_ca",
    "BL_c": "BL_ca",
    "BR_c": "BR_ca",
}
nodes = []
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    if output in view_sources:
        continue
    if output == "lastB":
        nodes.extend(
            [
                onnx.helper.make_node(
                    "Unsqueeze", ["last_s", "oh_axis0"], ["last_vec"]
                ),
                onnx.helper.make_node(
                    "Cast", ["last_vec"], ["last_i64_for_oh"], to=TensorProto.INT64
                ),
                onnx.helper.make_node(
                    "OneHot",
                    ["last_i64_for_oh", "depth30", "oh_values"],
                    ["lastM"],
                    axis=-1,
                ),
            ]
        )
        continue
    if output == "lastM":
        continue
    if output in {"TR_v", "BL_v", "BR_v"}:
        equations = {
            "TR_v": b"nchw,h,zw->nc",
            "BL_v": b"nchw,zh,w->nc",
            "BR_v": b"nchw,zh,zw->nc",
        }
        next(a for a in node.attribute if a.name == "equation").s = equations[output]
    for index, name in enumerate(node.input):
        if name in view_sources:
            node.input[index] = view_sources[name]
    nodes.append(node)

del model.graph.node[:]
model.graph.node.extend(nodes)

remove = {"rshp4", "ar30"}
initializers = [item for item in model.graph.initializer if item.name not in remove]
initializers.extend(
    [
        numpy_helper.from_array(np.array(30, dtype=np.int64), "depth30"),
        numpy_helper.from_array(np.array([0.0, 1.0], dtype=np.float32), "oh_values"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "oh_axis0"),
    ]
)
del model.graph.initializer[:]
model.graph.initializer.extend(initializers)
del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
