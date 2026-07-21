#!/usr/bin/env python3
"""Low-memory scalar-color rewrite for task216 component selection."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
model = onnx.load(ROOT / "tmp_v89" / "task216.onnx")
graph = model.graph
del graph.value_info[:]

# Replace Slice(float 2x20x20) -> Cast -> occupancy QConv with a tiny dilated
# float Conv that both shrinks 30 to 20 and encodes colors as scalar 1/2.
del graph.node[:3]
color_w = np.zeros((1, 10, 2, 2), np.float32)
color_w[0, 1, 0, 0] = 1
color_w[0, 2, 0, 0] = 2
corner_w = np.array([[[[2, 0], [0, 3]]]], np.uint8)  # zp=2 => [[0,-2],[-2,1]]
graph.initializer.extend([
    numpy_helper.from_array(color_w, "scalar_color_w"),
    numpy_helper.from_array(corner_w, "scalar_corner_w"),
    numpy_helper.from_array(np.array(2, np.uint8), "corner_w_zp2"),
    numpy_helper.from_array(np.array(1.5, np.float32), "corner_y_scale"),
    numpy_helper.from_array(np.array([[[[1]]]], np.uint8), "red_w"),
    numpy_helper.from_array(np.array(1, np.uint8), "red_x_zp1"),
    numpy_helper.from_array(np.array([[[[1]], [[2]]]], np.uint8), "chan12"),
])
prefix = [
    helper.make_node("Conv", ["input", "scalar_color_w"], ["color_f"],
                     dilations=[10, 10], kernel_shape=[2, 2], name="scalar_color"),
    helper.make_node("Cast", ["color_f"], ["color"],
                     to=TensorProto.UINT8, name="color_u8"),
    helper.make_node("QLinearConv",
                     ["color", "x_scale", "x_zp", "scalar_corner_w", "x_scale",
                      "corner_w_zp2", "corner_y_scale", "x_zp"],
                     ["cmap"], kernel_shape=[2, 2], pads=[1, 1, 0, 0],
                     name="corner_map"),
]
for index, node in enumerate(prefix):
    graph.node.insert(index, node)

# Scalar color is sufficient for extent discovery and the final crop.
for node in graph.node:
    for index, name in enumerate(node.input):
        if name == "c12":
            node.input[index] = "color"

# Feed scalar color directly to rectangle sums. Since every rectangle is full
# of color 1 with red cells encoded as 2, sum(color) - area == red count.
red = next(node for node in graph.node if "red3" in node.output)
graph.node.remove(red)
for node in graph.node:
    for index, name in enumerate(node.input):
        if name == "red3":
            node.input[index] = "color"
# The extra singleton channel propagates through batched MatMul for free. Extend
# diagonal GatherND indices from [batch,row,col] to [batch,channel,row,col].
diag = next(value for value in graph.initializer if value.name == "diag_idx")
diag_index = list(graph.initializer).index(diag)
del graph.initializer[diag_index]
graph.initializer.insert(diag_index, numpy_helper.from_array(
    np.array([[0, 0, i, i] for i in range(4)], np.int64), "diag_idx"
))

counts = next(node for node in graph.node if "counts" in node.output)
counts.output[0] = "color_sums"
counts_index = list(graph.node).index(counts)
graph.node.insert(counts_index + 1, helper.make_node(
    "Sub", ["rowend", "rows"], ["box_heights"], name="box_heights",
))
graph.node.insert(counts_index + 2, helper.make_node(
    "Sub", ["colend", "cols"], ["box_widths"], name="box_widths",
))
graph.node.insert(counts_index + 3, helper.make_node(
    "Mul", ["box_heights", "box_widths"], ["box_areas"], name="box_areas",
))
graph.node.insert(counts_index + 4, helper.make_node(
    "Sub", ["color_sums", "box_areas"], ["counts"], name="red_counts",
))

# Convert the winning scalar crop back to channels 1/2 immediately before the
# final (free) Pad output.
crop = next(node for node in graph.node if "crop" in node.output)
crop.output[0] = "crop_scalar"
crop_index = list(graph.node).index(crop)
graph.node.insert(crop_index + 1, helper.make_node(
    "Equal", ["crop_scalar", "chan12"], ["crop_bool"], name="crop_onehot",
))
graph.node.insert(crop_index + 2, helper.make_node(
    "Cast", ["crop_bool"], ["crop"], to=TensorProto.UINT8, name="crop_u8",
))
graph.output[0].type.tensor_type.elem_type = TensorProto.UINT8
graph.value_info.extend([
    helper.make_tensor_value_info("crop_scalar", TensorProto.UINT8, [1, 1, 1, 1]),
    helper.make_tensor_value_info("crop_bool", TensorProto.BOOL, [1, 2, 1, 1]),
    helper.make_tensor_value_info("crop", TensorProto.UINT8, [1, 2, 1, 1]),
])

used = {name for node in graph.node for name in node.input}
for value in list(graph.initializer):
    if value.name not in used:
        graph.initializer.remove(value)

onnx.checker.check_model(model, full_check=True)
target = Path(__file__).resolve().parent / "task216_scalar_color.onnx"
onnx.save(model, target)
print(target)
