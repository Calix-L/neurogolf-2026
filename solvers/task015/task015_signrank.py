#!/usr/bin/env python3
"""Low sign-rank, exact-spatial task015 solver.

The scorer thresholds logits at zero.  Therefore the five-color identity
matrix need not be represented exactly (rank five): the rank-three quadratic
``eps - (output_color-input_color)^2`` has exactly the required signs.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "task015_signrank.onnx"


def build() -> onnx.ModelProto:
    phase = np.zeros((9, 30), np.float32)
    for k in range(9):
        for x in range(9):
            phase[k, x] = np.sqrt(.2) * np.sin(np.pi * (k + 1) * (x + 1) / 10)
    adjacency = np.asarray(
        [2 * np.cos(np.pi * (k + 1) / 10) for k in range(9)], np.float32
    )
    response_base = np.stack([np.ones(9, np.float32), adjacency])

    routes = 6
    left = np.zeros((routes, 10), np.float32)
    right = np.zeros((routes, 10), np.float32)
    row_select = np.zeros((routes, 2), np.float32)
    col_select = np.zeros((routes, 2), np.float32)

    # eps-(o-i)^2 with normalized color coordinates.  eps is below the
    # closest distinct-color squared distance (1/81), so equality is positive
    # and every unequal pair is negative.
    z = np.arange(10, dtype=np.float32) / 9
    eps = np.float32(.004)
    left[0] = eps - z * z
    right[0] = 1
    left[1] = 2 * z
    right[1] = z
    left[2] = 1
    right[2] = -(z * z)
    row_select[:3, 0] = 1
    col_select[:3, 0] = 1

    # Blue: orange rook-neighbors and background suppression.
    for route, vertical in ((3, True), (4, False)):
        left[route, 7] = 1
        left[route, 0] = -.01
        right[route, 1] = 1
        row_select[route, 1 if vertical else 0] = 1
        col_select[route, 0 if vertical else 1] = 1

    # Red: yellow diagonal-neighbors and background suppression.
    left[5, 4] = 1
    left[5, 0] = -.01
    right[5, 2] = 1
    row_select[5, 1] = 1
    col_select[5, 1] = 1

    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])
    node = helper.make_node(
        "Einsum",
        ["input", "phase", "phase", "right", "row_select", "response_base",
         "col_select", "response_base", "left", "phase", "phase"],
        ["output"],
        equation="nirc,ur,vc,ti,ts,su,tq,qv,to,uR,vC->noRC",
    )
    graph = helper.make_graph([node], "task015_signrank", [x], [y], [
        numpy_helper.from_array(phase, "phase"),
        numpy_helper.from_array(left, "left"),
        numpy_helper.from_array(right, "right"),
        numpy_helper.from_array(response_base, "response_base"),
        numpy_helper.from_array(row_select, "row_select"),
        numpy_helper.from_array(col_select, "col_select"),
    ])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    onnx.save(build(), OUT)
    print(OUT)
