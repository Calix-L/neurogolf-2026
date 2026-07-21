#!/usr/bin/env python3
"""Build the minimal local-adjacency parser suggested by ARC explanations.

This is deliberately an independent probe.  It is promoted only if it passes
the complete fixed corpus and then the official fresh generator gate.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "task118_local_adjacency.onnx"


def init(name: str, value: np.ndarray) -> onnx.TensorProto:
    return numpy_helper.from_array(value, name=name)


def main() -> None:
    # A cell is selected iff its centre is gray (5) and at least one cardinal
    # neighbour is red (2): 4*gray + sum(red_neighbours) - 4 > 0.
    weight = np.zeros((1, 10, 3, 3), dtype=np.float32)
    weight[0, 5, 1, 1] = 4.0
    weight[0, 2, 0, 1] = 1.0
    weight[0, 2, 1, 0] = 1.0
    weight[0, 2, 1, 2] = 1.0
    weight[0, 2, 2, 1] = 1.0

    nodes = [
        # ARC-GEN 50846271 has height <=25 and width <=27.  Negative trailing
        # pads crop the unused suffix while the leading +1 keeps centred 3x3
        # coordinates aligned with the original canvas.
        helper.make_node(
            "Conv", ["input", "weight", "bias"], ["score"],
            kernel_shape=[3, 3], pads=[1, 1, -4, -2],
        ),
        helper.make_node("Greater", ["score", "zero"], ["mask_crop"]),
        helper.make_node(
            "Pad", ["mask_crop", "pads", "pad_value", "axes"], ["mask"],
            mode="constant",
        ),
        helper.make_node("Where", ["mask", "cyan", "input"], ["output"]),
    ]
    initializers = [
        init("weight", weight),
        init("bias", np.asarray([-4.0], dtype=np.float32)),
        init("zero", np.asarray(0.0, dtype=np.float32)),
        init("pads", np.asarray([0, 0, 5, 3], dtype=np.int64)),
        init("pad_value", np.asarray(False, dtype=np.bool_)),
        init("axes", np.asarray([2, 3], dtype=np.int64)),
        init("cyan", np.eye(10, dtype=np.float32)[8].reshape(1, 10, 1, 1)),
    ]
    graph = helper.make_graph(
        nodes,
        "task118_local_adjacency",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=8,
    )
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
