#!/usr/bin/env python3
"""Trade task092's dynamic int64 zero prefix for ten cheap parameters."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


HERE = Path(__file__).resolve().parent
model = onnx.load(HERE / "task092_horizontal_scatternd.onnx")
graph = model.graph
del graph.value_info[:]

zero_node = next(node for node in graph.node if "h_zero_i64" in node.output)
concat = next(node for node in graph.node if "h_indices" in node.output)
graph.node.remove(zero_node)
concat.input[:] = ["h_zero_prefix", "h_row_i64"]
graph.initializer.append(
    numpy_helper.from_array(np.zeros((1, 1, 5, 2), dtype=np.int64), "h_zero_prefix")
)

onnx.checker.check_model(model, full_check=True)
target = HERE / "task092_static_index_prefix.onnx"
onnx.save(model, target)
print(target)
