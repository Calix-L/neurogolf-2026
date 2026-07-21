#!/usr/bin/env python3
"""Exact task001 dynamic ConvTranspose with a signed 6x3 outer layout."""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
indices = numpy_helper.from_array(np.zeros((1, 1, 3, 3), np.int64), name="indices")
half = numpy_helper.from_array(np.asarray(0.5, np.float32), name="half")
# Dilation 3 places +centered in rows 0:3 and -centered in rows 3:6.
split = numpy_helper.from_array(
    np.asarray([1.0, -1.0], np.float32).reshape(1, 1, 2, 1), name="split"
)
nodes = [
    helper.make_node("GatherElements", ["input", "indices"], ["background"], axis=1),
    helper.make_node("Sub", ["background", "half"], ["centered"]),
    helper.make_node(
        "ConvTranspose", ["centered", "split"], ["layout"],
        dilations=[3, 1], kernel_shape=[2, 1],
    ),
    # layout top = background-0.5; bottom = 0.5-background.
    # The bottom half routes foreground products through input[:,:,:3,:3].
    # The top half hits guaranteed-background kernel rows 9:12 and supplies
    # the background OR term at the same final coordinates.
    helper.make_node(
        "ConvTranspose", ["layout", "input"], ["output"],
        strides=[3, 3], pads=[9, 0, 6, 6],
    ),
]
graph = helper.make_graph(
    nodes,
    "task001_signed_split156",
    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
    [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
    [indices, half, split],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
HERE.mkdir(parents=True, exist_ok=True)
onnx.save(model, HERE / "task001_signed_split156.onnx")
