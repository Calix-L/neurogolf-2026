#!/usr/bin/env python3
"""Replace vector mod/div renderer mapping with a compact three-stride table."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task080_dense_stride_packed_neighbors.onnx"
OUTPUT = HERE / "task080_packed_neighbors_table_indices.onnx"

model = onnx.load(SOURCE)
nodes = []
drop_outputs = {
    "safe_name_40", "safe_name_82", "stride_minus_one", "safe_name_83",
    "safe_name_86", "safe_name_87",
}
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    if output in drop_outputs:
        continue
    if output == "safe_name_80":
        next(a for a in node.attribute if a.name == "to").i = TensorProto.UINT8
        nodes.append(node)
    elif output == "safe_name_81":
        nodes.append(helper.make_node(
            "Squeeze", ["stride_index_i64"], ["renderer_branch"], axes=[0],
        ))
        nodes.append(helper.make_node(
            "Gather", ["renderer_table", "renderer_branch"],
            ["renderer_inside"], axis=0,
        ))
        node.input[:] = ["renderer_positions", "safe_name_80"]
        nodes.append(node)
    elif output == "safe_name_88":
        node.input[:] = ["safe_name_81", "renderer_inside", "outside_u8"]
        nodes.append(node)
    else:
        nodes.append(node)
del model.graph.node[:]
model.graph.node.extend(nodes)

remove = {"safe_name_21", "safe_name_24", "safe_name_25", "one_f16"}
kept = [x for x in model.graph.initializer if x.name not in remove]
table = np.zeros((3, 30), dtype=np.uint8)
for branch, stride in enumerate((3, 4, 5)):
    for pos in range(30):
        table[branch, pos] = 10 if pos % stride == stride - 1 else pos // stride
kept.extend([
    numpy_helper.from_array(table, "renderer_table"),
    numpy_helper.from_array(np.arange(30, dtype=np.uint8), "renderer_positions"),
    numpy_helper.from_array(np.asarray([11], dtype=np.uint8), "outside_u8"),
])
del model.graph.initializer[:]
model.graph.initializer.extend(kept)

del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
