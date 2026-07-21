#!/usr/bin/env python3
"""Exact task196 connected-component rejection in packed uint16 row bitsets."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
OUT = HERE / "task196_bitset.onnx"

nodes = []
inits = []


def init(name, value, dtype=None):
    a = np.asarray(value, dtype=dtype)
    inits.append(numpy_helper.from_array(a, name))
    return name


def node(op, inputs, output, **attrs):
    nodes.append(helper.make_node(op, inputs, [output], **attrs))
    return output


# Fixed logical task canvas is at most 15x15 in the scorer's 30x30 encoding.
# Project channel 1 and pack its first 15 columns directly from the scorer
# input. This avoids materializing the 15x15 FLOAT blue slice.
blue_channel = init("blue_channel", np.eye(10, dtype=np.float32)[1])
column_bits = init("column_bits", [2**j if j < 15 else 0 for j in range(30)], np.float32)
row_s = init("row_s", [0], np.int64)
row_e = init("row_e", [15], np.int64)
row_axis = init("row_axis", [1], np.int64)
two = init("two", 2, np.uint16)
all15 = init("all15", 32767, np.uint16)
zero1 = init("zero1", [[0]], np.uint16)
slice_axes = init("slice_axes", [1], np.int64)
slice_u_s = init("slice_u_s", [0], np.int64)
slice_u_e = init("slice_u_e", [15], np.int64)
slice_d_s = init("slice_d_s", [2], np.int64)
slice_d_e = init("slice_d_e", [17], np.int64)
dilate_up_idx = init("dilate_up_idx", [0, 0] + list(range(1, 14)), np.int64)
dilate_down_idx = init("dilate_down_idx", list(range(1, 15)) + [14], np.int64)

packed30 = node("Einsum", ["input", blue_channel, column_bits], "packed30", equation="bkhw,k,w->bh")
packed_f = node("Slice", [packed30, row_s, row_e, row_axis], "packed_f")
packed4 = node("Cast", [packed_f], "packed4", to=TensorProto.UINT16)
B = packed4


def neighbors(x, prefix):
    # ORT 1.24 lacks a UINT16 BitShift kernel. Unsigned Mul/Div by two are
    # exact logical shifts for our nonnegative 15-bit values.
    # The harmless bit-15 overflow is outside B and is discarded by every
    # restricted propagation / final B mask, so no extra 15-bit clamp tensor
    # is needed here.
    left = node("Mul", [x, two], prefix + "_left")
    right = node("Div", [x, two], prefix + "_right")
    padded = node("Concat", [zero1, x, zero1], prefix + "_padded", axis=1)
    up = node("Slice", [padded, slice_u_s, slice_u_e, slice_axes], prefix + "_up")
    down = node("Slice", [padded, slice_d_s, slice_d_e, slice_axes], prefix + "_down")
    return left, right, up, down


# A blue pixel is an endpoint/defect iff fewer than two of its four cardinal
# neighbours are blue. Compute "at least two" in bit-sliced form.
L, R, U, D = neighbors(B, "bn")
lr_and = node("BitwiseAnd", [L, R], "lr_and")
ud_and = node("BitwiseAnd", [U, D], "ud_and")
lr_or = node("BitwiseOr", [L, R], "lr_or")
ud_or = node("BitwiseOr", [U, D], "ud_or")
cross = node("BitwiseAnd", [lr_or, ud_or], "cross")
pairs0 = node("BitwiseOr", [lr_and, ud_and], "pairs0")
atleast2 = node("BitwiseOr", [pairs0, cross], "atleast2")
not2 = node("BitwiseXor", [atleast2, all15], "not2")
bad = node("BitwiseAnd", [B, not2], "bad")


def dilate(x, prefix, restrict=True):
    # MaxPool in the reference uses the full 3x3 neighbourhood, including
    # diagonals. Expand horizontally first, then take adjacent rows of that
    # expanded mask; this is the exact separable square dilation.
    l = node("Mul", [x, two], prefix + "_left")
    r = node("Div", [x, two], prefix + "_right")
    lr = node("BitwiseOr", [l, r], prefix + "_lr")
    h = node("BitwiseOr", [lr, x], prefix + "_h")
    # Edge clamping is equivalent to zero padding here because h (the center
    # row) is already part of the dilation union. Reused Gather indices avoid
    # charging a fresh 17-element padded tensor on every round.
    up = node("Gather", [h, dilate_up_idx], prefix + "_up", axis=1)
    down = node("Gather", [h, dilate_down_idx], prefix + "_down", axis=1)
    ud = node("BitwiseOr", [up, down], prefix + "_ud")
    spread = node("BitwiseOr", [h, ud], prefix + "_spread")
    if restrict:
        return node("BitwiseAnd", [spread, B], prefix + "_restricted")
    return spread


# Match the established exact graph: four restricted propagation rounds and
# one final unrestricted neighbour test.
cur = bad
for i in range(4):
    cur = dilate(cur, f"d{i}", True)
near_bad = dilate(cur, "d4", False)
not_bad = node("BitwiseXor", [near_bad, all15], "not_bad")
closed = node("BitwiseAnd", [B, not_bad], "closed")

# Unpack row bitsets and restore the scorer's one-hot 30x30 output encoding.
unsq_axes = init("unsq_axes", [1, 3], np.int64)
bits = init("bits", np.array([2**j for j in range(15)], np.uint16).reshape(1, 1, 1, 15))
closed4 = node("Unsqueeze", [closed, unsq_axes], "closed4")
selected_bits = node("BitwiseAnd", [closed4, bits], "selected_bits")
green = node("Equal", [selected_bits, bits], "green")
pad_pads = init("pad_pads", [0, 0, 15, 15], np.int64)
pad_axes = init("pad_axes", [2, 3], np.int64)
green_full = node("Pad", [green, pad_pads, "", pad_axes], "green_full", mode="constant")
c3 = init("c3", np.eye(10, dtype=np.float32)[3].reshape(1, 10, 1, 1))
node("Where", [green_full, c3, "input"], "output")

graph = helper.make_graph(
    nodes,
    "task196_bitset",
    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
    [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
    inits,
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
model.ir_version = 10
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUT)
print(OUT)
