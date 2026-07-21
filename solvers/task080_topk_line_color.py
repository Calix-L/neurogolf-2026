#!/usr/bin/env python3
"""Find the grid-line color as the second-most-common input color."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task080_packed_neighbors_table_indices.onnx"
OUTPUT = HERE / "task080_table_indices_topk_line.onnx"

model = onnx.load(SOURCE)
nodes = []
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    if output == "nonzero_counts":
        nodes.append(helper.make_node(
            "TopK", ["color_counts", "top2_k"], ["top2_values", "top2_indices"],
            axis=1, largest=1, sorted=1,
        ))
        nodes.append(helper.make_node(
            "ReduceMax", ["top2_indices"], ["line_idx1"], axes=[1], keepdims=1,
        ))
    elif output in {"line_idx0", "line_idx1"}:
        continue
    else:
        nodes.append(node)
del model.graph.node[:]
model.graph.node.extend(nodes)

remove = {"end10"}
kept = [x for x in model.graph.initializer if x.name not in remove]
kept.extend([
    numpy_helper.from_array(np.asarray([2], dtype=np.int64), "top2_k"),
])
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
