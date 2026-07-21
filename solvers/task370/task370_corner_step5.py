#!/usr/bin/env python3
"""Keep copy four's 3x3 lane and reduce clipped copy five to one corner."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)
model = onnx.load(ROOT / "tmp_v111/task370.onnx")
graph = model.graph
init = {item.name: item for item in graph.initializer}

# The compact late branch now handles only copy four.  By copy five, any
# remaining part of the >=3-spaced sprite is a single canvas-corner pixel.
init["kv34"].CopyFrom(numpy_helper.from_array(
    np.array([4], dtype=np.int8).reshape(1, 1, 1), "kv34"))
init["shpf34"].CopyFrom(numpy_helper.from_array(np.array([9], np.int64), "shpf34"))

flat_concat = next(i for i, node in enumerate(graph.node)
                   if node.output and node.output[0] == "flat16")
corner_nodes = [
    helper.make_node("Mul", ["step_r", "k5"], ["ksr5"]),
    helper.make_node("Mul", ["step_c", "k5"], ["ksc5"]),
    helper.make_node("Add", ["rmin", "ksr5"], ["top5"]),
    helper.make_node("Add", ["cmin", "ksc5"], ["left5"]),
    helper.make_node("Sub", ["z1", "sr"], ["roff_corner"]),
    helper.make_node("Sub", ["z1", "sc"], ["coff_corner"]),
    helper.make_node("Add", ["top5", "roff_corner"], ["row5"]),
    helper.make_node("Add", ["left5", "coff_corner"], ["col5"]),
    helper.make_node("Clip", ["row5", "z0", "h1"], ["rc5"]),
    helper.make_node("Clip", ["col5", "z0", "w1"], ["cc5"]),
    helper.make_node("Equal", ["row5", "rc5"], ["rok5"]),
    helper.make_node("Equal", ["col5", "cc5"], ["cok5"]),
    helper.make_node("And", ["rok5", "cok5"], ["upd5"]),
    helper.make_node("Cast", ["rc5"], ["rc16_5"], to=TensorProto.INT16),
    helper.make_node("Cast", ["cc5"], ["cc16_5"], to=TensorProto.INT16),
    helper.make_node("Mul", ["rc16_5", "c20_16"], ["rx20_5"]),
    helper.make_node("Add", ["rx20_5", "cc16_5"], ["flat5"]),
]
for offset, node in enumerate(corner_nodes):
    graph.node.insert(flat_concat + offset, node)

flat = next(node for node in graph.node if node.output and node.output[0] == "flat16")
flat.input.append("flat5")
updates = next(node for node in graph.node if node.output and node.output[0] == "flat_upd")
updates.input.append("upd5")
graph.initializer.append(numpy_helper.from_array(np.array(5, dtype=np.int8), "k5"))

shapes = {
    "ksr34": [1, 1, 1], "ksc34": [1, 1, 1],
    "top34": [1, 1, 1], "left34": [1, 1, 1],
    "rows34": [1, 3, 1], "cols34": [1, 1, 3],
    "rc34": [1, 3, 1], "cc34": [1, 1, 3],
    "rok34": [1, 3, 1], "cok34": [1, 1, 3],
    "valid34": [1, 3, 3], "upd2d34": [1, 1, 3, 3], "upd34": [9],
    "rc16_34": [1, 3, 1], "cc16_34": [1, 1, 3],
    "rx20_34": [1, 3, 1], "flat2d34": [1, 3, 3], "flat34": [9],
    "flat16": [67], "flat_idx": [67], "flat_upd": [67],
}
for value_info in graph.value_info:
    if value_info.name not in shapes:
        continue
    dims = value_info.type.tensor_type.shape.dim
    del dims[:]
    for value in shapes[value_info.name]:
        dims.add().dim_value = value

used = {name for node in graph.node for name in node.input}
kept = [item for item in graph.initializer if item.name in used]
del graph.initializer[:]
graph.initializer.extend(kept)
onnx.checker.check_model(model, full_check=True)
target = HERE / "task370_corner_step5.onnx"
onnx.save(model, target)
print(target)
