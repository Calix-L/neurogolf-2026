#!/usr/bin/env python3
"""Cost-zero task067: retain columns whose matching input row exists."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


HERE = Path(__file__).resolve().parent

node = helper.make_node(
    "Einsum",
    ["input", "input"],
    ["output"],
    equation="ncrs,ndsi->ncrs",
)
graph = helper.make_graph(
    [node],
    "task067_cost0_square_crop",
    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
    [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
)
model = helper.make_model(
    graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8
)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, HERE / "task067.onnx")
