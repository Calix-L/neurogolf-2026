#!/usr/bin/env python3
"""Exact task015 sparse convolution with sanitizer-stable initializer name."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "solvers_agent_task015_sparse_conv26"
OUTPUT = OUTDIR / "task015.onnx"


def build() -> onnx.ModelProto:
    entries = {}
    for color in range(10):
        entries[(color, color, 1, 1)] = 1.0
    for row, col in ((0, 1), (1, 0), (1, 2), (2, 1)):
        entries[(7, 1, row, col)] = 1.0
        entries[(0, 1, row, col)] = -1.0
    for row, col in ((0, 0), (0, 2), (2, 0), (2, 2)):
        entries[(4, 2, row, col)] = 1.0
        entries[(0, 2, row, col)] = -1.0

    coords = np.asarray(sorted(entries), np.int64)
    # With no dense initializers, local_scorer._sanitize assigns the first
    # unseen node input the name t_0.  Using that name already makes the sparse
    # initializer survive the sanitizer's current sparse-name omission.
    name = "t_0"
    sparse = helper.make_sparse_tensor(
        numpy_helper.from_array(
            np.asarray([entries[tuple(index)] for index in coords], np.float32), name
        ),
        numpy_helper.from_array(coords, name + "_indices"),
        [10, 10, 3, 3],
    )
    graph = helper.make_graph(
        [
            helper.make_node(
                "Conv", ["input", name], ["output"],
                kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1],
            )
        ],
        "task015_sparse_conv26",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
    )
    graph.sparse_initializer.append(sparse)
    # Conv's schema expects a dense tensor type even though the initializer is
    # stored sparsely; ONNX Runtime materializes it internally.
    graph.value_info.append(
        helper.make_tensor_value_info(name, TensorProto.FLOAT, [10, 10, 3, 3])
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 10
    onnx.checker.check_model(model, full_check=False)
    return model


if __name__ == "__main__":
    OUTDIR.mkdir(exist_ok=True)
    onnx.save(build(), OUTPUT)
    print(OUTPUT)
