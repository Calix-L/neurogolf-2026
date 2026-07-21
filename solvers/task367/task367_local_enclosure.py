#!/usr/bin/env python3
"""Build a compact local directional-enclosure solver for task367."""

from pathlib import Path

import onnx
import numpy as np
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "solvers_task367_directional_enclosure" / "task367.onnx"
target = Path(__file__).with_name("task367_local_enclosure.onnx")

model = onnx.load(source)
nodes = list(model.graph.node)

# Rectangles are allowed to start one cell outside the canvas.  In that case
# the canvas boundary is the missing side of the rectangle.
edge = np.zeros((1, 1, 20, 20), dtype=np.uint8)
edge[:, :, (0, -1), :] = 1
edge[:, :, :, (0, -1)] = 1
model.graph.initializer.append(numpy_helper.from_array(edge, "edge_mask"))
wall_with_edge = helper.make_node("Max", ["wall", "edge_mask"], ["wall_aug"], name="wall_aug")

# A generated rectangle is at most 7x7, hence an interior cell is never more
# than five cells away from each of its four border sides.  Restricting the
# directional windows prevents unrelated distant boxes from enclosing a cell.
for index, pads in zip(range(4, 8), ([0, 5, 0, 0], [0, 0, 0, 5],
                                    [5, 0, 0, 0], [0, 0, 5, 0])):
    node = nodes[index]
    node.input[0] = "wall_aug"
    del node.attribute[:]
    node.attribute.extend([
        helper.make_attribute("kernel_shape", [1, 6] if index < 6 else [6, 1]),
        helper.make_attribute("pads", pads),
    ])

# Min is variadic.  Combining the four directional tests and the background
# mask in one node avoids materialising three redundant 20x20 tensors.
combined = helper.make_node(
    "Min", ["left", "right", "up", "down", "bg"], ["fill_u8"], name="fill_u8"
)
model.graph.ClearField("node")
model.graph.node.extend(nodes[:4] + [wall_with_edge] + nodes[4:8] + [combined] + nodes[12:])
onnx.checker.check_model(model, full_check=True)
onnx.save(model, target)
print(target)
