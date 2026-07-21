#!/usr/bin/env python3
"""Use 4x4 only for copies 2/3 and 3x3 for clipped copies 4/5."""

from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/zealous9230_neurogolf7300/submission7300+" / "task370.onnx"
HERE = Path(__file__).resolve().parent
model = onnx.load(SOURCE)
graph = model.graph
init = {item.name: item for item in graph.initializer}
nodes = list(graph.node)

# Vectorize the 4x4 branch over copy offsets 2 and 3.
graph.initializer.append(numpy_helper.from_array(
    np.array([2, 3], dtype=np.int8).reshape(2, 1, 1), name="kv23"))
nodes[73].op_type = "Mul"
nodes[73].input[:] = ["step_r", "kv23"]
nodes[73].output[:] = ["ksr23"]
nodes[74].op_type = "Mul"
nodes[74].input[:] = ["step_c", "kv23"]
nodes[74].output[:] = ["ksc23"]
graph.node.insert(75, onnx.helper.make_node("Add", ["rmin", "ksr23"], ["top2"],
                                            name="top23"))
graph.node.insert(76, onnx.helper.make_node("Add", ["cmin", "ksc23"], ["left2"],
                                            name="left23"))

# Node indices after insertion shift by two.  The former late-copy branch now
# handles copies 4 and 5 with its original compact 3x3 crop.
nodes = list(graph.node)
late_mul_r = next(node for node in nodes if "ksr34" in node.output)
late_mul_c = next(node for node in nodes if "ksc34" in node.output)
init["kv34"].CopyFrom(numpy_helper.from_array(
    np.array([4, 5], dtype=np.int8).reshape(2, 1, 1), name="kv34"))

init["shpf2"].CopyFrom(numpy_helper.from_array(np.array([32], np.int64), name="shpf2"))
# Raw late branch remains two 3x3 lanes (18 elements).
init["shpf34"].CopyFrom(numpy_helper.from_array(np.array([18], np.int64), name="shpf34"))

shapes = {
    "ksr23": [2, 1, 1], "ksc23": [2, 1, 1],
    "top2": [2, 1, 1], "left2": [2, 1, 1],
    "rows2": [2, 4, 1], "cols2": [2, 1, 4],
    "rc2": [2, 4, 1], "cc2": [2, 1, 4],
    "rok2": [2, 4, 1], "cok2": [2, 1, 4],
    "valid2": [2, 4, 4], "upd2d2": [1, 2, 4, 4], "upd2": [32],
    "rc16_2": [2, 4, 1], "cc16_2": [2, 1, 4],
    "rx20_2": [2, 4, 1], "flat2d2": [2, 4, 4], "flat2": [32],
    "flat16": [75], "flat_idx": [75], "flat_upd": [75],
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
target = HERE / "task370_split_step3.onnx"
onnx.save(model, target)
print(target)
