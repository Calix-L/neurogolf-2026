#!/usr/bin/env python3
"""Exact task001 with a rank-3 mixed-radix membership relation.

For output coordinate r=3*a+p and source coordinate x in {0,1,2}, the
quadratic-simplex construction reduces to

    K[r,x] = 1[a=x] + 1[p=x].

The first three rows of K are invertible.  Consequently the source one-hot
factor can be obtained from the same K table through a 3x3 gauge matrix, so
one 30x3 table serves both ends of every row/column contraction.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent


def build() -> onnx.ModelProto:
    relation = np.zeros((30, 3), np.float32)
    for r in range(9):
        outer, inner = divmod(r, 3)
        relation[r, outer] += 1
        relation[r, inner] += 1
    # relation[:3] @ gauge is the 3x3 identity source-coordinate basis.
    gauge = np.linalg.inv(relation[:3]).astype(np.float32)
    colour = np.array([2.0] + [-1.0] * 9, np.float32)

    node = helper.make_node(
        "Einsum",
        ["input", "input", "colour", "colour",
         "relation", "relation", "gauge",
         "relation", "relation", "gauge"],
        ["output"],
        equation="ncab,ndpq,c,d,rk,pl,lk,su,qv,vu->ncrs",
    )
    graph = helper.make_graph(
        [node],
        "task001_relation109",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        [numpy_helper.from_array(colour, "colour"),
         numpy_helper.from_array(relation, "relation"),
         numpy_helper.from_array(gauge, "gauge")],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8
    )
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    output = HERE / "task001_relation109.onnx"
    onnx.save(build(), output)
    print(output)
