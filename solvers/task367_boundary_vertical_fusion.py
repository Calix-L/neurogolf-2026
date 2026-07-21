#!/usr/bin/env python3
"""task367: fuse the vertical boundary and six-background seed detectors."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v319_safe080_table" / "task367.onnx"
OUT = Path(__file__).with_name("task367_boundary_vertical_fused.onnx")

model = onnx.load(SRC)
graph = model.graph


def array(name):
    return numpy_helper.to_array(next(item for item in graph.initializer
                                      if item.name == name))


wm = array("Wm")
bm = array("Bm")
wv = array("Wv")
bh = array("Bh")

# q_v_main retains the two asymmetric connector detectors.
for name, value in (("Wm", wm[:2].copy()), ("Bm", bm[:2].copy())):
    item = next(item for item in graph.initializer if item.name == name)
    item.CopyFrom(numpy_helper.from_array(value, name))

# The old main channel 2 has nonzeros only in kernel column 2.  Align its
# four vertical taps at rows 0..3 and the forward 1x6 detector at rows 1..6.
# For binary background/occupancy codes:
#   s2 = 2*bg_center - occupied_above - occupied_below
#   sv = sum(bg_center..bg_plus5) - 5
# If s2>0, bg_center=1 and therefore sv>=-4, so 5*s2+sv>0. If neither
# detector is positive, both scores are <=0. This proves exact OR support.
fused = np.zeros((1, 2, 7, 1), dtype=np.int8)
fused[0, :, 0:4, 0] += (5 * wm[2, :, :, 2]).astype(np.int8)
fused[0, 0, 1:7, 0] += wv[0, 0, :, 0]
fused_bias = np.array([5 * int(bm[2]) + int(bh[0])], dtype=np.int32)

nodes = []
for index, node in enumerate(graph.node):
    if index == 6:
        nodes.append(helper.make_node(
            "QLinearConv",
            ["v_u8", "qs", "zu", "W_boundary_vertical", "qs", "zi",
             "qs", "zu", "B_boundary_vertical"],
            ["v_s1v"], kernel_shape=[7, 1], pads=[1, 0, 5, 0],
            name="q_boundary_vertical_fused",
        ))
    else:
        copied = onnx.NodeProto()
        copied.CopyFrom(node)
        nodes.append(copied)

initializers = list(graph.initializer)
initializers.extend([
    numpy_helper.from_array(fused, "W_boundary_vertical"),
    numpy_helper.from_array(fused_bias, "B_boundary_vertical"),
])
used = {value for node in nodes for value in node.input if value}
initializers = [item for item in initializers if item.name in used]

del graph.node[:]
graph.node.extend(nodes)
del graph.initializer[:]
graph.initializer.extend(initializers)
del graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
