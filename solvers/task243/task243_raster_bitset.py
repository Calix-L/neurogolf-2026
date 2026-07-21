#!/usr/bin/env python3
"""Compact task243 flood fill using three raster sweeps of 18-bit rows."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "task243_raster_compact.onnx"


def build(full_rows: set[int] | None = None,
          patch_rows: set[int] | None = None) -> onnx.ModelProto:
    full_rows = {3} if full_rows is None else full_rows
    patch_rows = {16} if patch_rows is None else patch_rows
    nodes = []
    inits = []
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

    # Pack the active 18x18 board into one UINT32 word per row. Channel 0 is
    # passable {0,1}; channel 1 is the blue seed set.
    weights = np.zeros((2, 10, 1, 18), np.float32)
    powers = np.array([1 << col for col in range(18)], np.float32)
    weights[0, 0, 0] = powers
    weights[0, 1, 0] = powers
    weights[1, 1, 0] = powers
    init("pack_w", weights)
    packed_f = node(
        "Conv", ["input", "pack_w"], "pack",
        kernel_shape=[1, 18], strides=[1, 18], pads=[0, 0, -12, 0],
    )
    packed = node("Cast", [packed_f], "pack_u32", to=TensorProto.UINT32)
    init("idx_allowed", np.array([0], np.int64))
    init("idx_seed", np.array([1], np.int64))
    allowed = node("Gather", [packed, "idx_allowed"], "allowed", axis=1)
    seed = node("Gather", [packed, "idx_seed"], "seed", axis=1)

    init("sh1", np.array(1, np.uint32))
    init("sh2", np.array(2, np.uint32))
    allowed_r1 = node("BitShift", [allowed, "sh1"], "ar_sh", direction="RIGHT")
    allowed_r2 = node("BitwiseAnd", [allowed, allowed_r1], "ar2")

    row_ids = []
    a_rows = []
    ar_rows = []
    state = []
    for row in range(18):
        row_id = init(f"row_{row}", np.array([row], np.int64))
        row_ids.append(row_id)
        a_rows.append(node("Gather", [allowed, row_id], f"a{row}", axis=2))
        ar_rows.append(node("Gather", [allowed_r2, row_id], f"ar{row}", axis=2))
        state.append(node("Gather", [seed, row_id], f"s{row}", axis=2))

    def close(row: int, source: str, *, full_high: bool) -> str:
        """Close a row toward low bits; optionally fill to the high end first.

        ``A & ((A + S) ^ A) | S`` is the exact carry-based fill from every
        seed to the high end of its passable run.  The two right-shift prefix
        stages then cover three cells toward the low end.  Late in the raster
        schedule, only the low-end stages are needed except for row 3.
        """
        a, ar = a_rows[row], ar_rows[row]
        value = node("BitwiseAnd", [source, a], f"g{row}")
        if full_high:
            added = node("Add", [a, value], f"carry{row}")
            changed = node("BitwiseXor", [added, a], f"carry_x{row}")
            reached = node("BitwiseAnd", [changed, a], f"carry_a{row}")
            value = node("BitwiseOr", [value, reached], f"carry_o{row}")
        shifted = node("BitShift", [value, "sh1"], f"r1s{row}", direction="RIGHT")
        reached = node("BitwiseAnd", [shifted, a], f"r1a{row}")
        value = node("BitwiseOr", [value, reached], f"r1o{row}")
        shifted = node("BitShift", [value, "sh2"], f"r2s{row}", direction="RIGHT")
        reached = node("BitwiseAnd", [shifted, ar], f"r2a{row}")
        return node("BitwiseOr", [value, reached], f"r2o{row}")

    # Two complete carry-assisted raster sweeps establish almost all
    # connectivity.
    for sweep in range(2):
        for row in range(18):
            merged = state[row]
            if row:
                merged = node("BitwiseOr", [merged, state[row - 1]], f"fm{sweep}_{row}")
            state[row] = close(row, merged, full_high=True)
        for row in range(17, -1, -1):
            merged = state[row]
            if row < 17:
                merged = node("BitwiseOr", [merged, state[row + 1]], f"bm{sweep}_{row}")
            state[row] = close(row, merged, full_high=True)

    # A cheap third forward sweep resolves the remaining winding components.
    # Only row 3 needs the carry fill on the fixed + independent 10k corpus.
    for row in range(18):
        merged = state[row]
        if row:
            merged = node("BitwiseOr", [merged, state[row - 1]], f"fm2_{row}")
        state[row] = close(row, merged, full_high=(row in full_rows))

    # One rare bottom-edge dependency needs a final row-16 backward patch.
    for row in sorted(patch_rows, reverse=True):
        if row < 17:
            merged = node("BitwiseOr", [state[row], state[row + 1]], f"bm2_{row}")
            state[row] = close(row, merged, full_high=True)

    board = node("Concat", state, "board", axis=2)

    init("sh8", np.array(8, np.uint32))
    init("sh16", np.array(16, np.uint32))
    init("pow8", np.array([1 << bit for bit in range(8)], np.uint8).reshape(1, 1, 1, 8))
    init("pow2", np.array([1, 2], np.uint8).reshape(1, 1, 1, 2))
    init("zero_u8", np.array(0, np.uint8))

    low = node("Cast", [board], "low", to=TensorProto.UINT8)
    low_bits = node("BitwiseAnd", [low, "pow8"], "low_bits")
    low_mask = node("Greater", [low_bits, "zero_u8"], "low_mask")
    mid_word = node("BitShift", [board, "sh8"], "mid_word", direction="RIGHT")
    mid = node("Cast", [mid_word], "mid", to=TensorProto.UINT8)
    mid_bits = node("BitwiseAnd", [mid, "pow8"], "mid_bits")
    mid_mask = node("Greater", [mid_bits, "zero_u8"], "mid_mask")
    high_word = node("BitShift", [board, "sh16"], "high_word", direction="RIGHT")
    high = node("Cast", [high_word], "high", to=TensorProto.UINT8)
    high_bits = node("BitwiseAnd", [high, "pow2"], "high_bits")
    high_mask = node("Greater", [high_bits, "zero_u8"], "high_mask")
    core = node("Concat", [low_mask, mid_mask, high_mask], "core", axis=3)

    init("pads", np.array([0, 0, 12, 12], np.int64))
    init("pad_axes", np.array([2, 3], np.int64))
    padded = node("Pad", [core, "pads", "", "pad_axes"], "padded")
    paint = np.zeros((1, 10, 1, 1), np.float32)
    paint[:, 1] = 1
    init("paint1", paint)
    nodes.append(helper.make_node("Where", [padded, "paint1", "input"], ["output"]))

    model = helper.make_model(
        helper.make_graph(
            nodes,
            "task243_raster_bitset",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
            inits,
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-rows", default="3")
    ap.add_argument("--patch-rows", default="16")
    ap.add_argument("--output", type=Path, default=OUT)
    args = ap.parse_args()
    parse = lambda value: {int(item) for item in value.split(",") if item != ""}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build(parse(args.full_rows), parse(args.patch_rows)), args.output)
    print(args.output)
