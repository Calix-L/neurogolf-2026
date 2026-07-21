#!/usr/bin/env python3
"""Build an exact bounding-box-area solver for task100."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "task100_exact.onnx"


def init(name, value):
    return numpy_helper.from_array(np.asarray(value), name=name)


def main():
    nodes = [
        helper.make_node("ReduceMax", ["input", "ax_w"], ["rows"], keepdims=1),
        helper.make_node("ReduceSum", ["rows", "ax_h"], ["height"], keepdims=1),
        helper.make_node("ReduceMax", ["input", "ax_h"], ["cols"], keepdims=1),
        helper.make_node("ReduceSum", ["cols", "ax_w"], ["width"], keepdims=1),
        helper.make_node("Mul", ["height", "width"], ["area"]),
        helper.make_node("Mul", ["area", "color_mask"], ["score"]),
        helper.make_node("ArgMax", ["score"], ["winner"], axis=1, keepdims=1),
        helper.make_node("Equal", ["winner", "channels"], ["selected"]),
        helper.make_node("Expand", ["selected", "shape2"], ["block"]),
        helper.make_node("Pad", ["block", "pads", "", "ax_hw"], ["output"],
                         mode="constant"),
    ]
    graph = helper.make_graph(
        nodes, "task100_exact",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        [
            init("ax_w", np.asarray([3], np.int64)),
            init("ax_h", np.asarray([2], np.int64)),
            init("ax_hw", np.asarray([2, 3], np.int64)),
            init("color_mask", np.asarray([0] + [1] * 9, np.float32).reshape(1, 10, 1, 1)),
            init("channels", np.arange(10, dtype=np.int64).reshape(1, 10, 1, 1)),
            init("shape2", np.asarray([2, 2], np.int64)),
            init("pads", np.asarray([0, 0, 28, 28], np.int64)),
        ])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
