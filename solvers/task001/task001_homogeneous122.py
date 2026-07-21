#!/usr/bin/env python3
"""Exact cost-122 task001 using two affine ternary equality factors."""

from pathlib import Path
import string

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent


def build() -> onnx.ModelProto:
    R = np.zeros((3, 30), np.float32)
    R[0, :9] = 1
    codes = np.array([-1, 0, 1], np.float32)
    for r in range(9):
        outer, inner = divmod(r, 3)
        R[1, r], R[2, r] = codes[outer], codes[inner]
    T = np.zeros((2, 2, 3), np.float32)
    T[0, 0, 0] = T[0, 1, 1] = 1
    T[1, 0, 0] = T[1, 1, 2] = 1

    # Coefficient order is [g*h, g*y, x*h, x*y].  The first form vanishes
    # on (-1,0),(0,1),(1,-1); the second on the other three unequal pairs.
    matrices = [
        np.array([[-1, 1], [-1, -3]], np.float32),
        np.array([[-1, -1], [1, -3]], np.float32),
    ]
    colour = np.array([2.0] + [-1.0] * 9, np.float32)
    pick = np.array([0.0, 1.0], np.float32)

    fixed = set("ncabdpqrstz")
    available = [x for x in string.ascii_letters if x not in fixed]
    feature_labels = iter(available[:8])
    latent_labels = iter(available[8:16])
    operands = ["ncab", "ndpq", "c", "d"]
    inputs = ["input", "input", "colour", "colour"]
    for out_axis, source_axis in (("r", "p"), ("s", "q")):
        for factor in range(2):
            i, j = next(feature_labels), next(feature_labels)
            h, k = next(latent_labels), next(latent_labels)
            operands.extend((f"ti{h}", f"{h}{out_axis}", f"{i}{j}",
                             f"zj{k}", f"{k}{source_axis}"))
            inputs.extend(("T", "R", f"M{factor}", "T", "R"))
    operands.append("z")
    inputs.append("pick")
    node = helper.make_node(
        "Einsum", inputs, ["output"],
        equation=",".join(operands) + "->ncrs",
    )
    graph = helper.make_graph(
        [node], "task001_homogeneous122",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        [numpy_helper.from_array(colour, "colour"),
         numpy_helper.from_array(R, "R"), numpy_helper.from_array(T, "T"),
         numpy_helper.from_array(pick, "pick")] +
        [numpy_helper.from_array(x, f"M{i}") for i, x in enumerate(matrices)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    output = HERE / "task001_homogeneous122.onnx"
    onnx.save(build(), output)
    print(output)
