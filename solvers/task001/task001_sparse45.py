#!/usr/bin/env python3
"""Exact task001 quadratic-simplex model with sparse initializers."""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent


def sparse(array: np.ndarray, name: str):
    coords = np.argwhere(array != 0).astype(np.int64)
    values = array[tuple(coords.T)]
    value_proto = numpy_helper.from_array(values, name)
    index_proto = numpy_helper.from_array(coords, name + "_indices")
    return helper.make_sparse_tensor(value_proto, index_proto, list(array.shape))


roots = np.array(
    [[1.0, 0.0], [-0.5, np.sqrt(3.0) / 2.0], [-0.5, -np.sqrt(3.0) / 2.0]],
    dtype=np.float32,
)
P = np.zeros((2, 30, 2), dtype=np.float32)
for r in range(9):
    outer, inner = divmod(r, 3)
    P[0, r], P[1, r] = roots[outer], roots[inner]
A = np.array([[1.0, 1.0 / np.sqrt(3.0)], [-1.0 / np.sqrt(3.0), 1.0]], np.float32)
v = np.array([2.0] + [-1.0] * 9, np.float32)
pick = np.array([0.0, 1.0], np.float32)

equation = (
    "ncab,ndpq,c,d,tri,ik,zpk,trj,lj,zpl,"
    "tsu,uv,zqv,tsx,yx,zqy,z->ncrs"
)
node = helper.make_node(
    "Einsum",
    ["input", "input", "v", "v", "P", "A", "P", "P", "A", "P",
     "P", "A", "P", "P", "A", "P", "pick"],
    ["output"], equation=equation,
)
graph = helper.make_graph(
    [node], "task001_sparse45",
    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
    [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
    [numpy_helper.from_array(v, "v"), numpy_helper.from_array(A, "A")],
)
graph.sparse_initializer.extend([sparse(P, "P"), sparse(pick, "pick")])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
onnx.checker.check_model(model, full_check=True)
out = HERE / "task001.onnx"
onnx.save(model, out)
print(out)
