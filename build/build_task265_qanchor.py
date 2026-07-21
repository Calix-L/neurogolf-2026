"""Detect empty 2x2 task265 anchors directly with a quantized convolution."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "solvers_agent_task265_binary/task265.onnx"
OUTPUT = ROOT / "solvers_agent_task265_qanchor/task265.onnx"


model = onnx.load(SOURCE)
graph = model.graph
by_output = {node.output[0]: node for node in graph.node}

# Effective kernel values are -1: stored weight 0 minus weight zero-point 1.
# With output zero-point 1, saturation implements max(1 - gray_count, 0),
# which is exactly the all-black 2x2 anchor predicate in one tensor.
qanchor = helper.make_node(
    "QLinearConv",
    ["gray18_u8", "qscale", "zp", "qweight", "qscale", "one", "qscale", "one"],
    ["anchor_u8"],
)
left_anchor = deepcopy(by_output["keep_u8"])
left_anchor.input[0] = "anchor_u8"
left_anchor.output[0] = "left_anchor_u8"
keep = helper.make_node("Sub", ["one", "left_anchor_u8"], ["keep_u8"])

nodes = []
for node in graph.node:
    output = node.output[0]
    if output == "gray_any_u8":
        continue
    if output == "anchor_u8":
        nodes.append(qanchor)
        continue
    if output == "keep_u8":
        nodes.extend([left_anchor, keep])
        continue
    nodes.append(node)
del graph.node[:]
graph.node.extend(nodes)

initializers = {item.name: item for item in graph.initializer}
initializers["one"].CopyFrom(numpy_helper.from_array(np.array(1, np.uint8), "one"))
graph.initializer.extend(
    [
        numpy_helper.from_array(np.array(1.0, np.float32), "qscale"),
        numpy_helper.from_array(np.array(0, np.uint8), "zp"),
        numpy_helper.from_array(np.zeros((1, 1, 2, 2), np.uint8), "qweight"),
    ]
)
used = {item for node in nodes for item in node.input if item}
for initializer in list(graph.initializer):
    if initializer.name not in used:
        graph.initializer.remove(initializer)
del graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
