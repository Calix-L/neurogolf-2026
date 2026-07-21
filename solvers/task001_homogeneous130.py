#!/usr/bin/env python3
"""Exact task001 using scalar ternary codes and homogeneous quartic delta."""

from pathlib import Path
import string

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent


def build() -> onnx.ModelProto:
    # R rows are validity, outer ternary code, and inner ternary code.
    # Invalid output coordinates have the zero homogeneous vector.
    R = np.zeros((3, 30), np.float32)
    R[0, :9] = 1
    codes = np.array([-1, 0, 1], np.float32)
    for r in range(9):
        outer, inner = divmod(r, 3)
        R[1, r], R[2, r] = codes[outer], codes[inner]

    # W[t,r,i] = sum_h T[t,i,h] R[h,r] gives [valid, outer-code]
    # for t=0 and [valid, inner-code] for t=1.
    T = np.zeros((2, 2, 3), np.float32)
    T[0, 0, 0] = T[0, 1, 1] = 1
    T[1, 0, 0] = T[1, 1, 2] = 1

    # For homogeneous vectors [g,x], [h,y], each matrix evaluates
    # x*h - g*y - root*g*h = x-y-root on valid coordinates.  The product
    # over all four nonzero ternary differences is positive exactly at x=y.
    matrices = []
    for root in (-2.0, -1.0, 1.0, 2.0):
        matrices.append(np.array([[-root, -1.0], [1.0, 0.0]], np.float32))

    colour = np.array([2.0] + [-1.0] * 9, np.float32)
    pick = np.array([0.0, 1.0], np.float32)

    fixed = set("ncabd pqrs tz".replace(" ", ""))
    available = [x for x in string.ascii_letters if x not in fixed]
    feature_labels = iter(available[:16])
    latent_labels = iter(available[16:32])
    operands = ["ncab", "ndpq", "c", "d"]
    inputs = ["input", "input", "colour", "colour"]

    # Four equality factors for (selected digit of r, inner digit of p),
    # and four more for the column pair.  The shared t selector preserves
    # the outer/inner coupling of the accepted cost-136 equation.
    for out_axis, source_axis in (("r", "p"), ("s", "q")):
        for factor in range(4):
            i, j = next(feature_labels), next(feature_labels)
            h, k = next(latent_labels), next(latent_labels)
            operands.extend((f"ti{h}", f"{h}{out_axis}", f"{i}{j}",
                             f"zj{k}", f"{k}{source_axis}"))
            inputs.extend(("T", "R", f"M{factor}", "T", "R"))
    operands.append("z")
    inputs.append("pick")
    equation = ",".join(operands) + "->ncrs"

    node = helper.make_node("Einsum", inputs, ["output"], equation=equation)
    initializers = [
        numpy_helper.from_array(colour, "colour"),
        numpy_helper.from_array(R, "R"),
        numpy_helper.from_array(T, "T"),
        numpy_helper.from_array(pick, "pick"),
    ] + [numpy_helper.from_array(value, f"M{i}") for i, value in enumerate(matrices)]
    graph = helper.make_graph(
        [node], "task001_homogeneous130",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    output = HERE / "task001_homogeneous130.onnx"
    model = build()
    onnx.save(model, output)
    print(output)
    print(onnx.helper.get_attribute_value(model.graph.node[0].attribute[0]).decode())
