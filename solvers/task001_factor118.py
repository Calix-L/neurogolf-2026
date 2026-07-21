#!/usr/bin/env python3
"""Exact cost-118 task001 by factoring the endpoint table across coordinates."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent


def build() -> onnx.ModelProto:
    roots = np.array(
        [[1.0, 0.0], [-0.5, np.sqrt(3.0) / 2.0],
         [-0.5, -np.sqrt(3.0) / 2.0]], np.float32
    )
    # P[t,r,i] = sum_h T[t,i,h] R[h,r].  The three R rows are the
    # constant feature and the outer/inner scalar simplex coordinates.
    R = np.zeros((3, 30), np.float32)
    R[0, :9] = 1.0
    for r in range(9):
        outer, inner = divmod(r, 3)
        R[1, r] = roots[outer, 1]
        R[2, r] = roots[inner, 1]
    T = np.zeros((2, 2, 3), np.float32)
    # root[k] = [1 - y[k]^2*2/3, y[k]] for the chosen equilateral roots.
    # On the three exact y values this reconstructs x = 1 or -1/2.
    # A direct linear constant/y representation is impossible, so retain the
    # exact x coordinate as a fourth spatial basis below.
    R4 = np.zeros((4, 30), np.float32)
    R4[0, :9] = 1.0
    for r in range(9):
        outer, inner = divmod(r, 3)
        R4[1, r] = roots[outer, 0]
        R4[2, r] = roots[outer, 1]
        R4[3, r] = roots[inner, 0]
    # The inner y coordinate equals the negative/positive outer-y sequence
    # under a fixed row permutation, so the 4-row attempt is not sufficient
    # without another row.  Build the exact five-row linear basis.
    R = np.zeros((5, 30), np.float32)
    R[0, :9] = 1.0
    for r in range(9):
        outer, inner = divmod(r, 3)
        R[1:3, r] = roots[outer]
        R[3:5, r] = roots[inner]
    T = np.zeros((2, 2, 5), np.float32)
    T[0, 0, 1] = T[0, 1, 2] = 1.0
    T[1, 0, 3] = T[1, 1, 4] = 1.0

    A = np.array([[1.0, 1.0 / np.sqrt(3.0)],
                  [-1.0 / np.sqrt(3.0), 1.0]], np.float32)
    colour = np.array([2.0] + [-1.0] * 9, np.float32)
    pick = np.array([0.0, 1.0], np.float32)

    equation = (
        "ncab,ndpq,c,d,tiA,Ar,ik,zkB,Bp,tjC,Cr,lj,zlD,Dp,"
        "tuE,Es,uv,zvF,Fq,txG,Gs,yx,zyH,Hq,z->ncrs"
    )
    inputs = [
        "input", "input", "colour", "colour",
        "T", "R", "A", "T", "R", "T", "R", "A", "T", "R",
        "T", "R", "A", "T", "R", "T", "R", "A", "T", "R",
        "pick",
    ]
    node = helper.make_node("Einsum", inputs, ["output"], equation=equation)
    graph = helper.make_graph(
        [node], "task001_factor",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        [numpy_helper.from_array(colour, "colour"),
         numpy_helper.from_array(R, "R"), numpy_helper.from_array(T, "T"),
         numpy_helper.from_array(A, "A"), numpy_helper.from_array(pick, "pick")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    output = HERE / "task001_factor.onnx"
    onnx.save(build(), output)
    print(output)
