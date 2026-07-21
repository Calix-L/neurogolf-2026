#!/usr/bin/env python3
"""Fuse task283's ternary encoder and unit-scale QLinearConv."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v198_pool" / "task283.onnx"
OUTPUT = Path(__file__).resolve().parent / "task283_fused_sparse_conv.onnx"


def main() -> None:
    source = onnx.load(SOURCE)
    dense = {item.name: numpy_helper.to_array(item) for item in source.graph.initializer}
    enc = dense["enc_w__cropped_0"].astype(np.float32)
    qweight = dense["q_w"].astype(np.float32)
    weight = qweight * enc
    bias = dense["q_b"].astype(np.float32)

    indices = np.argwhere(weight != 0).astype(np.int64)
    values = numpy_helper.from_array(weight[tuple(indices.T)], "fused_w")
    sparse_weight = helper.make_sparse_tensor(
        values, numpy_helper.from_array(indices), list(weight.shape)
    )

    graph = helper.make_graph(
        [helper.make_node(
            "Conv", ["input", "fused_w", "fused_b"], ["output"],
            kernel_shape=[3, 3], pads=[1, 1, 1, 1], name="fused_sparse_conv",
        )],
        "task283_fused_sparse_conv",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        [numpy_helper.from_array(bias, "fused_b")],
        sparse_initializer=[sparse_weight],
        value_info=[helper.make_tensor_value_info("fused_w", TensorProto.FLOAT, list(weight.shape))],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = source.ir_version
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT, "nonzero_weights", len(indices))


if __name__ == "__main__":
    main()
