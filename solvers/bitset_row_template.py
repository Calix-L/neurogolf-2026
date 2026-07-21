"""Small reusable ONNX helpers for 30-column row bitsets.

The scorer charges every intermediate tensor, so masks stay as one UINT32 per
row until the final conversion back to a 30x30 BOOL tensor.
"""
from __future__ import annotations

import numpy as np
from onnx import TensorProto, helper, numpy_helper


def initializer(name, value):
    return numpy_helper.from_array(np.asarray(value), name=name)


def add_pack_channel_rows(nodes, inits, *, input_name: str, channel: int,
                          output: str, prefix: str) -> None:
    """Pack columns 0..29 of one one-hot channel into UINT32 row words."""
    weights = np.zeros((1, 10, 1, 15), np.float32)
    weights[0, channel, 0] = (1 << np.arange(15)).astype(np.float32)
    w = f"{prefix}_pack_w"
    inits.append(initializer(w, weights))
    raw = f"{prefix}_pack_f"
    packed = f"{prefix}_pack_u"
    nodes.append(helper.make_node("Conv", [input_name, w], [raw],
                                  strides=[1, 15]))
    nodes.append(helper.make_node("Cast", [raw], [packed],
                                  to=TensorProto.UINT32))
    starts = f"{prefix}_starts"
    ends0 = f"{prefix}_end0"
    ends1 = f"{prefix}_end1"
    axes = f"{prefix}_axes"
    inits.extend([
        initializer(starts, np.array([0], np.int64)),
        initializer(ends0, np.array([1], np.int64)),
        initializer(ends1, np.array([2], np.int64)),
        initializer(axes, np.array([3], np.int64)),
        initializer(f"{prefix}_shift15", np.array(15, np.uint32)),
    ])
    lo, hi, hi_shift = (f"{prefix}_{x}" for x in ("lo", "hi", "hi_shift"))
    nodes.append(helper.make_node("Slice", [packed, starts, ends0, axes], [lo]))
    nodes.append(helper.make_node("Slice", [packed, ends0, ends1, axes], [hi]))
    nodes.append(helper.make_node("BitShift", [hi, f"{prefix}_shift15"],
                                  [hi_shift], direction="LEFT"))
    nodes.append(helper.make_node("BitwiseOr", [lo, hi_shift], [output]))


def add_unpack_rows30(nodes, inits, *, packed: str, output: str,
                      prefix: str) -> None:
    """Unpack UINT32 [1,1,30,1] row words once, at the output boundary."""
    shifts = f"{prefix}_byte_shifts"
    bits8 = f"{prefix}_bits8"
    bits6 = f"{prefix}_bits6"
    zero = f"{prefix}_zero"
    inits.extend([
        initializer(shifts, np.array([[[[0, 8, 16, 24]]]], np.uint32)),
        initializer(bits8, np.array([[[[1, 2, 4, 8, 16, 32, 64, 128]]]],
                                    np.uint8)),
        initializer(bits6, np.array([[[[1, 2, 4, 8, 16, 32]]]], np.uint8)),
        initializer(zero, np.array(0, np.uint8)),
    ])
    shifted, bytes_ = f"{prefix}_shifted", f"{prefix}_bytes"
    nodes.append(helper.make_node("BitShift", [packed, shifts], [shifted],
                                  direction="RIGHT"))
    nodes.append(helper.make_node("Cast", [shifted], [bytes_],
                                  to=TensorProto.UINT8))
    starts = f"{prefix}_starts"
    axes = f"{prefix}_axes"
    inits.extend([
        initializer(starts, np.array([0, 1, 2, 3], np.int64)),
        initializer(axes, np.array([3], np.int64)),
    ])
    bool_chunks = []
    for i, width in enumerate((8, 8, 8, 6)):
        s, e = f"{prefix}_s{i}", f"{prefix}_e{i}"
        chunk, masked, flag = (f"{prefix}_{kind}{i}"
                               for kind in ("chunk", "masked", "flag"))
        inits.extend([
            initializer(s, np.array([i], np.int64)),
            initializer(e, np.array([i + 1], np.int64)),
        ])
        nodes.append(helper.make_node("Slice", [bytes_, s, e, axes], [chunk]))
        nodes.append(helper.make_node("BitwiseAnd", [chunk, bits8 if width == 8 else bits6],
                                      [masked]))
        nodes.append(helper.make_node("Greater", [masked, zero], [flag]))
        bool_chunks.append(flag)
    nodes.append(helper.make_node("Concat", bool_chunks, [output], axis=3))
