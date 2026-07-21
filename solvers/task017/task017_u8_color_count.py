#!/usr/bin/env python3
"""Count present task017 colors entirely in UINT8."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task017_hist6_slice.onnx"
OUTPUT = HERE / "task017_hist6_slice_u8count.onnx"

model = onnx.load(SOURCE)
nodes = list(model.graph.node)
start = next(i for i, node in enumerate(nodes) if node.output == ["colors_present_i32"])
end = next(i for i, node in enumerate(nodes) if node.output == ["color_count"])
assert [node.op_type for node in nodes[start:end + 1]] == [
    "Cast", "ReduceSum", "Squeeze", "Cast"
]
replacement = [
    helper.make_node("Cast", ["colors_present"], ["colors_present_u8"],
                     name="colors_present_u8", to=TensorProto.UINT8),
    helper.make_node("ReduceSum", ["colors_present_u8", "last_axis"],
                     ["color_count_u8"], name="color_count_u8", keepdims=0),
]
rebuilt = nodes[:start] + replacement + nodes[end + 1:]
for node in rebuilt:
    node.input[:] = ["color_count_u8" if value == "color_count" else
                     "six_u8" if value == "six_i32" else value
                     for value in node.input]
del model.graph.node[:]
model.graph.node.extend(rebuilt)
used = {value for node in rebuilt for value in node.input if value}
kept = [init for init in model.graph.initializer if init.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
model.graph.name = "task017_hist6_slice_u8count"
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
