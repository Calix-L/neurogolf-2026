#!/usr/bin/env python3
"""Create ScatterND's two zero index components by left-padding row ids."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


HERE = Path(__file__).resolve().parent
model = onnx.load(HERE / "task092_horizontal_scatternd.onnx")
graph = model.graph
del graph.value_info[:]

zero = next(node for node in graph.node if "h_zero_i64" in node.output)
concat = next(node for node in graph.node if "h_indices" in node.output)
index = list(graph.node).index(zero)
graph.node.remove(zero)
graph.node.remove(concat)
graph.initializer.append(numpy_helper.from_array(
    np.array([0, 0, 0, 2, 0, 0, 0, 0], dtype=np.int64), "h_index_pads"
))
graph.node.insert(index, helper.make_node(
    "Pad", ["h_row_i64", "h_index_pads"], ["h_indices"],
    mode="constant", name="h_index_triples",
))
unused_shape = next(value for value in graph.initializer if value.name == "safe_name_8")
graph.initializer.remove(unused_shape)

onnx.checker.check_model(model, full_check=True)
target = HERE / "task092_pad_indices.onnx"
onnx.save(model, target)
print(target)
