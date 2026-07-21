#!/usr/bin/env python3
"""Port task118's safe packed-color logic into Zealous's compact layout."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
model = onnx.load(ROOT / "datasets/zealous9230_neurogolf7300/submission7300+" / "task118.onnx")
graph = model.graph

# Replace channel-2 extraction with v94's packed scalar: red=65, gray=64,
# background=0.  Negative trailing pads retain Zealous's compact 25x27 crop.
n0, n1 = graph.node[0], graph.node[1]
n0.op_type = "Conv"
n0.input[:] = ["input", "packed_w"]
del n0.attribute[:]
n0.attribute.extend([
    helper.make_attribute("kernel_shape", [1, 1]),
    helper.make_attribute("pads", [0, 0, -5, -3]),
])
n1.op_type = "Cast"
n1.input[:] = ["ch2"]
del n1.attribute[:]
n1.attribute.append(helper.make_attribute("to", TensorProto.UINT8))

# Binary cross kernels and packed-input quantization reproduce the safe count
# scores while keeping the smaller 21x23 score maps.
for name in ("scoreK2", "scoreK3"):
    tensor = next(t for t in graph.initializer if t.name == name)
    array = (numpy_helper.to_array(tensor) > 0).astype(np.uint8)
    graph.initializer.remove(tensor)
    graph.initializer.append(numpy_helper.from_array(array, name=name))
for node in graph.node[2:4]:
    node.input[:] = [node.input[0], "scale1", "zp64", node.input[3],
                     "scale1", "zero_u8", "scale1", "zero_u8"]

# Safe center detection: local 7x7 maximum plus the v94 absolute minimum count
# (2 for short arms, 3 for long arms).
pool = next(node for node in graph.node if "pool" in node.output)
for attr in pool.attribute:
    if attr.name == "kernel_shape": attr.ints[:] = [7, 7]
    if attr.name == "pads": attr.ints[:] = [3, 3, 3, 3]
ismax = next(node for node in graph.node if "is_max" in node.output)
ismax_index = next(i for i, node in enumerate(graph.node) if node is ismax)
graph.node.remove(ismax)
graph.node.insert(ismax_index, helper.make_node(
    "Where", ["useArm2", "min2", "min3"], ["min_score"], name="select_min_score"))
graph.node.insert(ismax_index + 1, helper.make_node(
    "Max", ["pool", "min_score"], ["pool_threshold"], name="threshold_pool"))
graph.node.insert(ismax_index + 2, helper.make_node(
    "GreaterOrEqual", ["score", "pool_threshold"], ["is_max"], name="safe_centers"))

cand = next(node for node in graph.node if "cand" in node.output)
cand.op_type = "Cast"
cand.input[:] = ["is_max"]
del cand.attribute[:]
cand.attribute.append(helper.make_attribute("to", TensorProto.UINT8))

expanded = next(node for node in graph.node if "expanded" in node.output)
expanded.input[:] = ["cand", "scale1", "zero_u8", "selK",
                     "scale1", "zero_u8", "sat_scale", "zero_u8"]

# The safe packed-color test changes only gray (64 + 255 wraps to 63).  Random
# background under a false stencil remains unequal to 63 and is untouched.
old_mask = next(node for node in graph.node if "mask_crop" in node.output)
mask_index = next(i for i, node in enumerate(graph.node) if node is old_mask)
graph.node.remove(old_mask)
graph.node.insert(mask_index, helper.make_node(
    "Add", ["ch2_u8", "expanded"], ["packed_target"], name="apply_stencil"))
graph.node.insert(mask_index + 1, helper.make_node(
    "Equal", ["packed_target", "target63"], ["mask_crop"], name="gray_to_cyan"))

packed_w = np.zeros((1, 10, 1, 1), dtype=np.float32)
packed_w[0, 2, 0, 0] = 65
packed_w[0, 5, 0, 0] = 64
graph.initializer.extend([
    numpy_helper.from_array(packed_w, name="packed_w"),
    helper.make_tensor("scale1", TensorProto.FLOAT, [], [1.0]),
    helper.make_tensor("zp64", TensorProto.UINT8, [], [64]),
    helper.make_tensor("zero_u8", TensorProto.UINT8, [], [0]),
    helper.make_tensor("sat_scale", TensorProto.FLOAT, [], [1.0 / 255.0]),
    helper.make_tensor("min2", TensorProto.UINT8, [], [2]),
    helper.make_tensor("min3", TensorProto.UINT8, [], [3]),
    helper.make_tensor("target63", TensorProto.UINT8, [], [63]),
])

# Remove constants no longer referenced by any node.
used = {name for node in graph.node for name in node.input}
for tensor in list(graph.initializer):
    if tensor.name not in used:
        graph.initializer.remove(tensor)

del graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
target = HERE / "task118_compact_baseline_repair.onnx"
onnx.save(model, target)
print(target)
