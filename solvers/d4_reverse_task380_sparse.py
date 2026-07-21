#!/usr/bin/env python3
"""Rotate task380 counter-clockwise with a 3-nnz sparse reversal matrix."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "task380_sparse_reverse.onnx"

node = helper.make_node(
    "Einsum", ["input", "reverse_sparse"], ["output"],
    equation="ncjk,ki->ncij")
graph = helper.make_graph(
    [node], "task380_sparse_reverse",
    [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                   [1, 10, 30, 30])],
    [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                   [1, 10, 30, 30])],
)
values = numpy_helper.from_array(np.ones(3, np.float32), "reverse_sparse")
indices = numpy_helper.from_array(
    np.asarray([[0, 2], [1, 1], [2, 0]], np.int64), "reverse_sparse_indices")
graph.sparse_initializer.append(helper.make_sparse_tensor(
    values, indices, [30, 30]))
graph.value_info.append(helper.make_tensor_value_info(
    "reverse_sparse", TensorProto.FLOAT, [30, 30]))
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
model.ir_version = 8
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
