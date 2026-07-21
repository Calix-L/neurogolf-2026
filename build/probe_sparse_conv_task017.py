#!/usr/bin/env python3
"""Probe whether a sparse Conv initializer is accepted by the official stack."""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


root = Path(__file__).resolve().parent
values = numpy_helper.from_array(np.ones(10, np.float32), "W")
indices = numpy_helper.from_array(
    np.stack(
        [np.arange(10), np.arange(10), np.zeros(10), np.zeros(10)], axis=1
    ).astype(np.int64)
)
weight = helper.make_sparse_tensor(values, indices, [10, 10, 1, 1])
node = helper.make_node("Conv", ["input", "W"], ["output"])
graph = helper.make_graph(
    [node],
    "sparse_conv_identity",
    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
    [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
    sparse_initializer=[weight],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
model.ir_version = 8
onnx.checker.check_model(model, full_check=True)
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
path = root / "probe_sparse_conv_task017.onnx"
onnx.save(model, path)

x = np.random.default_rng(17).normal(size=(1, 10, 30, 30)).astype(np.float32)
y = ort.InferenceSession(path.read_bytes()).run(None, {"input": x})[0]
print(path)
print("max_abs_error", float(np.max(np.abs(x - y))))
