#!/usr/bin/env python3
"""Build a low-memory exact stripe-denoiser for NeuroGolf task359.

The ARC rule is the mode of the concatenated row and column at every cell.
Generated instances are either vertical or horizontal stripes with sparse
noise.  We score both orientations globally, then expose only the winning
directional color mask.  Making the final broadcasted Where the graph output
avoids materializing a 30x30 color-index intermediate.
"""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


OUT = Path(__file__).resolve().parent / "task359.onnx"


def node(op, inputs, outputs, **attrs):
    return helper.make_node(op, inputs, outputs, **attrs)


nodes = [
    node("ReduceSum", ["input"], ["cc"], axes=[2], keepdims=1),
    node("ReduceSum", ["input"], ["rc"], axes=[3], keepdims=1),
    node("ReduceMax", ["cc"], ["cb"], axes=[1], keepdims=1),
    node("ReduceMax", ["rc"], ["rb"], axes=[1], keepdims=1),
    node("ReduceSum", ["cb"], ["cs"], keepdims=0),
    node("ReduceSum", ["rb"], ["rs"], keepdims=0),
    node("GreaterOrEqual", ["cs", "rs"], ["vertical"]),
    # Counts and maxima are small exact integers.  Multiplying the maximum by
    # 0.999 makes Greater equivalent to equality for every positive maximum,
    # while an empty row/column remains all-false (0 > 0 is false).
    node("Mul", ["cb", "scale"], ["ct"]),
    node("Mul", ["rb", "scale"], ["rt"]),
    node("Greater", ["cc", "ct"], ["cmb"]),
    node("Greater", ["rc", "rt"], ["rmb"]),
    # ORT 1.24 has no CPU Where kernel for bool X/Y.  Directional casts are
    # only 300 bytes each and still avoid the old 900-byte color-index map.
    node("Cast", ["cmb"], ["cm"], to=TensorProto.UINT8),
    node("Cast", ["rmb"], ["rm"], to=TensorProto.UINT8),
    node("Where", ["vertical", "cm", "rm"], ["output"]),
]

graph = helper.make_graph(
    nodes,
    "task359_low_memory",
    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
    [helper.make_tensor_value_info("output", TensorProto.UINT8, [1, 10, 30, 30])],
    [helper.make_tensor("scale", TensorProto.FLOAT, [], [0.999])],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
model.ir_version = 7
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
