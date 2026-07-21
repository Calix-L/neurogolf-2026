#!/usr/bin/env python3
"""Compile task077's 20x21 morphology into packed UINT32 row operations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "task077_row_bitset.onnx"


def build() -> onnx.ModelProto:
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    counter = 0

    def node(op: str, inputs: list[str], prefix: str, **attrs) -> str:
        nonlocal counter
        output = f"{prefix}_{counter}"
        counter += 1
        nodes.append(helper.make_node(op, inputs, [output], **attrs))
        return output

    def init(name: str, value: np.ndarray) -> str:
        inits.append(numpy_helper.from_array(value, name))
        return name

    # Channel 2 contains the marker/outline.  The negative bottom pad crops the
    # active generator canvas to 20 rows while stride 21 packs each row once.
    pack_w = np.zeros((1, 10, 1, 21), np.float32)
    pack_w[0, 2, 0] = np.array([1 << col for col in range(21)], np.float32)
    init("pack_w", pack_w)
    packed_f = node(
        "Conv", ["input", "pack_w"], "pack",
        kernel_shape=[1, 21], strides=[1, 21], pads=[0, 0, -10, 0],
    )
    red = node("Cast", [packed_f], "red", to=TensorProto.UINT32)

    init("row_axis", np.array([2], np.int64))
    init("row_pad1", np.array([1, 1], np.int64))
    init("row_pad2", np.array([2, 2], np.int64))
    init("start0", np.array([0], np.int64))
    init("start1", np.array([1], np.int64))
    init("start2", np.array([2], np.int64))
    init("start3", np.array([3], np.int64))
    init("start4", np.array([4], np.int64))
    init("end20", np.array([20], np.int64))
    init("end21", np.array([21], np.int64))
    init("end22", np.array([22], np.int64))
    init("end23", np.array([23], np.int64))
    init("end24", np.array([24], np.int64))

    def bit_or(values: list[str], prefix: str) -> str:
        out = values[0]
        for index, value in enumerate(values[1:]):
            out = node("BitwiseOr", [out, value], f"{prefix}_{index}")
        return out

    # V = vertical radius-2 dilation of R.
    # Pad once, then take four fixed 20-row views.  This is 200 scored bytes
    # cheaper than four independent Slice->Pad pairs.
    red_pad2 = node("Pad", [red, "row_pad2", "", "row_axis"], "red_pad2")
    vertical_views = [
        node("Slice", [red_pad2, start, end, "row_axis"], f"vview{index}")
        for index, (start, end) in enumerate((
            ("start0", "end20"), ("start1", "end21"),
            ("start3", "end23"), ("start4", "end24"),
        ))
    ]
    vertical = bit_or([red] + vertical_views, "vertical")

    init("sh1", np.array(1, np.uint32))
    init("sh2", np.array(2, np.uint32))

    def horizontal_radius2(value: str, prefix: str) -> str:
        shifted = []
        for amount, direction in ((1, "LEFT"), (1, "RIGHT"),
                                  (2, "LEFT"), (2, "RIGHT")):
            shifted.append(node(
                "BitShift", [value, "sh1" if amount == 1 else "sh2"],
                f"{prefix}_{direction.lower()}{amount}", direction=direction,
            ))
        return bit_or([value] + shifted, f"{prefix}_or")

    # QLinearConv([1,3,1], y_scale=3) is exactly center OR (left AND right)
    # on binary inputs.
    left = node("BitShift", [vertical, "sh1"], "vleft", direction="LEFT")
    right = node("BitShift", [vertical, "sh1"], "vright", direction="RIGHT")
    between = node("BitwiseAnd", [left, right], "vbetween")
    vertical_gate = node("BitwiseOr", [vertical, between], "vertical_gate")

    state = red
    for round_index in range(3):
        spread = horizontal_radius2(state, f"h{round_index}")
        state = node("BitwiseAnd", [spread, vertical_gate], f"f{round_index}")

    # Final QLinearConv([1,3,1], y_scale=3.9) is center OR (up AND down).
    state_pad1 = node("Pad", [state, "row_pad1", "", "row_axis"], "state_pad1")
    down = node("Slice", [state_pad1, "start0", "end20", "row_axis"],
                "final_down")
    up = node("Slice", [state_pad1, "start2", "end22", "row_axis"],
              "final_up")
    bridge = node("BitwiseAnd", [up, down], "final_bridge")
    support = node("BitwiseOr", [state, bridge], "support")
    fill = node("BitwiseXor", [support, red], "fill")

    # Decode only once.  Three UINT8 chunks cover the 21 live columns.
    init("sh8", np.array(8, np.uint32))
    init("sh16", np.array(16, np.uint32))
    init("pow8", np.array([1 << bit for bit in range(8)], np.uint8)
         .reshape(1, 1, 1, 8))
    init("pow5", np.array([1 << bit for bit in range(5)], np.uint8)
         .reshape(1, 1, 1, 5))
    chunks = []
    for index, shift in enumerate((0, 8, 16)):
        word = fill
        if shift:
            word = node("BitShift", [fill, "sh8" if shift == 8 else "sh16"],
                        f"unpack_shift{shift}", direction="RIGHT")
        narrow = node("Cast", [word], f"unpack_u8_{index}", to=TensorProto.UINT8)
        masked = node("BitwiseAnd", [narrow, "pow8" if index < 2 else "pow5"],
                      f"unpack_bits_{index}")
        chunks.append(node("Cast", [masked], f"unpack_bool_{index}",
                           to=TensorProto.BOOL))
    core = node("Concat", chunks, "core", axis=3)

    init("output_pads", np.array([0, 0, 10, 9], np.int64))
    init("spatial_axes", np.array([2, 3], np.int64))
    full = node("Pad", [core, "output_pads", "", "spatial_axes"], "full")
    paint = np.zeros((1, 10, 1, 1), np.float32)
    paint[:, 4] = 1
    init("paint4", paint)
    nodes.append(helper.make_node("Where", [full, "paint4", "input"], ["output"]))

    graph = helper.make_graph(
        nodes,
        "task077_row_bitset",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        inits,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=10)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    HERE.mkdir(parents=True, exist_ok=True)
    onnx.save(build(), OUTPUT)
    print(OUTPUT)
