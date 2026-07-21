#!/usr/bin/env python3
"""Render task182 directly into the original float one-hot input.

Only selected color-1 pixels change.  Padding the boolean recolor mask and
broadcasting the encoded target one-hot vector lets one final Where produce the
model output, removing the scalar out_id, padded scalar canvas and final Equal.
"""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)
model = onnx.load(ROOT / "tmp_v94" / "task182.onnx")
graph = model.graph

old_tail = {"out_id", "out_pad", "output"}
for node in list(graph.node):
    if old_tail.intersection(node.output):
        graph.node.remove(node)

graph.initializer.append(helper.make_tensor("false_pad", TensorProto.BOOL, [], [False]))
graph.node.extend([
    helper.make_node(
        "Pad", ["recolor_b", "pad18_pads_30_16", "false_pad", "red_axes"],
        ["recolor_pad"], mode="constant", name="pad_recolor_mask"),
    helper.make_node(
        "Equal", ["enc", "chvals"], ["encoded_onehot"],
        name="encoded_color_onehot"),
    helper.make_node(
        "Cast", ["encoded_onehot"], ["encoded_onehot_f32"],
        to=TensorProto.FLOAT, name="encoded_onehot_to_float"),
    helper.make_node(
        "Where", ["recolor_pad", "encoded_onehot_f32", "input"], ["output"],
        name="direct_onehot_recolor"),
])

# The final Where is float because it reuses the competition input directly.
output = graph.output[0]
output.type.tensor_type.elem_type = TensorProto.FLOAT

onnx.checker.check_model(model, full_check=True)
target = HERE / "task182_direct_onehot_output.onnx"
onnx.save(model, target)
print(target)
