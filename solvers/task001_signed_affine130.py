#!/usr/bin/env python3
"""Exact cost-130 task001 via affine signed dynamic ConvTranspose routing."""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
indices = numpy_helper.from_array(np.zeros((1, 1, 3, 3), np.int64), name="indices")
# With dilation 3 this writes q=1+2B into rows 0:3 and p=1-2B
# into rows 3:6.  The scalar bias is shared by both copies.
split = numpy_helper.from_array(
    np.asarray([2.0, -2.0], np.float32).reshape(1, 1, 2, 1), name="split"
)
split_bias = numpy_helper.from_array(np.asarray([1.0], np.float32), name="split_bias")
output_bias = numpy_helper.from_array(
    np.asarray([-1.5] + [0.0] * 9, np.float32), name="output_bias"
)
nodes = [
    helper.make_node("GatherElements", ["input", "indices"], ["background"], axis=1),
    helper.make_node(
        "ConvTranspose", ["background", "split", "split_bias"], ["layout"],
        dilations=[3, 1], kernel_shape=[2, 1],
    ),
    # Top layout rows multiply guaranteed-background kernel rows 9:12 and
    # therefore affect only output channel zero. Bottom layout rows multiply
    # the live 3x3 dynamic kernel and route the foreground self-product.
    helper.make_node(
        "ConvTranspose", ["layout", "input", "output_bias"], ["output"],
        strides=[3, 3], pads=[9, 0, 6, 6],
    ),
]
graph = helper.make_graph(
    nodes,
    "task001_signed_affine130",
    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
    [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
    [indices, split, split_bias, output_bias],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
HERE.mkdir(parents=True, exist_ok=True)
onnx.save(model, HERE / "task001_signed_affine130.onnx")
