#!/usr/bin/env python3
"""Make task138 cover ARC-GEN's legal 24-row crops without square padding."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
model = onnx.load(ROOT / "tmp_v89" / "task138.onnx")
graph = model.graph
del graph.value_info[:]

graph.initializer.extend([
    numpy_helper.from_array(np.arange(24, dtype=np.int32), "row_range24"),
    numpy_helper.from_array(np.arange(24, dtype=np.int32) > 0, "row_gt_zero24"),
])
for output in ("row_idx_raw", "row_lt_last"):
    node = next(node for node in graph.node if output in node.output)
    node.input[0] = "row_range24"
row_inner = next(node for node in graph.node if "row_inner_bool" in node.output)
row_inner.input[0] = "row_gt_zero24"

# A 24x23 crop is the exact generator maximum. Direct axis-specific pools avoid
# the baseline's square-only transpose trick.
old_outputs = {
    "seed_transposed", "seed_axis", "fill_forward", "fill_reverse", "fill_axis",
    "fill_transposed", "fill_back",
}
first = min(index for index, node in enumerate(graph.node)
            if old_outputs.intersection(node.output))
for node in list(graph.node):
    if old_outputs.intersection(node.output):
        graph.node.remove(node)
replacement = [
    helper.make_node("MaxPool", ["inner_color"], ["fill_down"],
                     kernel_shape=[24, 1], pads=[23, 0, 0, 0], name="fill_down"),
    helper.make_node("MaxPool", ["inner_color"], ["fill_up"],
                     kernel_shape=[24, 1], pads=[0, 0, 23, 0], name="fill_up"),
    helper.make_node("MaxPool", ["inner_color"], ["fill_right"],
                     kernel_shape=[1, 23], pads=[0, 22, 0, 0], name="fill_right"),
    helper.make_node("MaxPool", ["inner_color"], ["fill_left"],
                     kernel_shape=[1, 23], pads=[0, 0, 0, 22], name="fill_left"),
    helper.make_node("Where", ["reverse_flag_4", "fill_up", "fill_down"],
                     ["fill_vertical"], name="choose_vertical_direction"),
    helper.make_node("Where", ["reverse_flag_4", "fill_left", "fill_right"],
                     ["fill_horizontal"], name="choose_horizontal_direction"),
    helper.make_node("Where", ["transpose_flag_4", "fill_horizontal", "fill_vertical"],
                     ["fill_back"], name="choose_axis"),
]
for offset, node in enumerate(replacement):
    graph.node.insert(first + offset, node)

pad30 = next(value for value in graph.initializer if value.name == "pad_scalar_to_30")
pad30.CopyFrom(numpy_helper.from_array(
    np.array([0, 0, 0, 0, 0, 0, 6, 7], dtype=np.int64), "pad_scalar_to_30"
))

onnx.checker.check_model(model, full_check=True)
target = Path(__file__).resolve().parent / "task138_truth24.onnx"
onnx.save(model, target)
print(target)
