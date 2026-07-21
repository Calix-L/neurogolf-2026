#!/usr/bin/env python3
"""Direct mixed-radix task001 routing with two small shared factors.

After viewing each spatial dimension as 10x3, the desired output coordinate is
already (outer, inner).  U/V select either the outer or inner source digit;
sharing ``t`` between rows and columns keeps the two required whole pixels.
"""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent


def build() -> onnx.ModelProto:
    # U[0] maps the 3 source coordinates into the first three outer slots;
    # U[1] leaves the outer coordinate free.  V does the converse for the
    # three inner slots.  Their product is the two-way routing relation.
    U = np.ones((2, 10, 3), np.float32)
    U[0] = 0
    U[0, np.arange(3), np.arange(3)] = 1
    V = np.ones((2, 3, 3), np.float32)
    V[1] = np.eye(3, dtype=np.float32)
    v = np.asarray([2.0] + [-1.0] * 9, np.float32)
    shape6 = np.asarray([1, 10, 10, 3, 10, 3], np.int64)
    shape4 = np.asarray([1, 10, 30, 30], np.int64)

    nodes = [
        helper.make_node("Reshape", ["input", "shape6"], ["x"]),
        helper.make_node(
            "Einsum",
            ["x", "x", "v", "v", "U", "V", "U", "V"],
            ["y"],
            equation="nchijk,ndapbq,c,d,tAp,tPp,tBq,tQq->ncAPBQ",
        ),
        helper.make_node("Reshape", ["y", "shape4"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes,
        "task001_direct98",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        [
            numpy_helper.from_array(U, "U"),
            numpy_helper.from_array(V, "V"),
            numpy_helper.from_array(v, "v"),
            numpy_helper.from_array(shape6, "shape6"),
            numpy_helper.from_array(shape4, "shape4"),
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8
    )
    onnx.checker.check_model(model, full_check=True)
    return onnx.shape_inference.infer_shapes(model, strict_mode=True)


if __name__ == "__main__":
    HERE.mkdir(exist_ok=True)
    target = HERE / "task001_direct98.onnx"
    onnx.save(build(), target)
    print(target)
