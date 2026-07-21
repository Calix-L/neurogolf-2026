#!/usr/bin/env python3
"""Replace task255's two dense Gathers + Or by compact 3-bit zone codes."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task255_v150.onnx"
OUTPUT = HERE / "task255_bitcode_fill.onnx"

model = onnx.load(SOURCE)
model.opset_import[0].version = 18
nodes = list(model.graph.node)
first = next(i for i, n in enumerate(nodes) if n.output and n.output[0] == "cis")
last = next(i for i, n in enumerate(nodes) if n.output and n.output[0] == "fill")

replacement = [
    helper.make_node("Cast", ["ev"], ["evu"], to=TensorProto.UINT8),
    helper.make_node("Cast", ["eh"], ["ehu"], to=TensorProto.UINT8),
    helper.make_node("Mul", ["evu", "bit_weights"], ["ev_bits"]),
    helper.make_node("Gather", ["ev_bits", "i0"], ["ev0"], axis=3),
    helper.make_node("Gather", ["ev_bits", "i1"], ["ev1"], axis=3),
    helper.make_node("Gather", ["ev_bits", "i2"], ["ev2"], axis=3),
    helper.make_node("BitwiseOr", ["ev0", "ev1"], ["ev01"]),
    helper.make_node("BitwiseOr", ["ev01", "ev2"], ["vcode"]),
    helper.make_node("Mul", ["ehu", "bit_weights_h"], ["eh_bits"]),
    helper.make_node("Gather", ["eh_bits", "i0"], ["eh0"], axis=2),
    helper.make_node("Gather", ["eh_bits", "i1"], ["eh1"], axis=2),
    helper.make_node("Gather", ["eh_bits", "i2"], ["eh2"], axis=2),
    helper.make_node("BitwiseOr", ["eh0", "eh1"], ["eh01"]),
    helper.make_node("BitwiseOr", ["eh01", "eh2"], ["hcode"]),
    helper.make_node("BitShift", ["c1", "vci"], ["vbit"], direction="LEFT"),
    helper.make_node("BitShift", ["c1", "hci"], ["hbit"], direction="LEFT"),
    # Vertical: row carries the availability code, column carries one bit.
    # Horizontal: row carries one bit, column carries the availability code.
    helper.make_node("Where", ["hasv", "vcode", "hbit"], ["row_code"]),
    helper.make_node("Where", ["hasv", "vbit", "hcode"], ["col_code"]),
    helper.make_node("Unsqueeze", ["row_code", "axes3"], ["row_code_4d"]),
    helper.make_node("Unsqueeze", ["col_code", "axes2"], ["col_code_4d"]),
    helper.make_node("BitwiseAnd", ["row_code_4d", "col_code_4d"], ["fill_u8"]),
    helper.make_node("Cast", ["fill_u8"], ["fill"], to=TensorProto.BOOL),
]
nodes[first:last + 1] = replacement
del model.graph.node[:]
model.graph.node.extend(nodes)
model.graph.initializer.append(
    numpy_helper.from_array(np.array([1, 2, 4], dtype=np.uint8), "bit_weights"))
model.graph.initializer.append(
    numpy_helper.from_array(np.array([[[[1], [2], [4]]]], dtype=np.uint8), "bit_weights_h"))
model.graph.initializer.extend([
    numpy_helper.from_array(np.array([3], dtype=np.int64), "axes3"),
    numpy_helper.from_array(np.array([2], dtype=np.int64), "axes2"),
    numpy_helper.from_array(np.array(0, dtype=np.int64), "i0"),
    numpy_helper.from_array(np.array(1, dtype=np.int64), "i1"),
    numpy_helper.from_array(np.array(2, dtype=np.int64), "i2"),
])
del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
