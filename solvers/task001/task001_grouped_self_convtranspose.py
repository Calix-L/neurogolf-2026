#!/usr/bin/env python3
"""Probe zero-parameter grouped self-ConvTranspose for task001."""
from pathlib import Path

import onnx
from onnx import TensorProto, helper


HERE = Path(__file__).resolve().parent
graph = helper.make_graph(
    [helper.make_node(
        "ConvTranspose", ["input", "input"], ["output"],
        group=10, strides=[3, 3], pads=[0, 0, 87, 87],
    )],
    "task001_grouped_self_convtranspose",
    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
    [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
HERE.mkdir(parents=True, exist_ok=True)
onnx.save(model, HERE / "task001_grouped_self_convtranspose.onnx")
