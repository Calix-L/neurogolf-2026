#!/usr/bin/env python3
"""Compact task286 flood fill using exact 25-bit row raster sweeps."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "task286_raster_full.onnx"


def build(pairs: int = 3, extra_forward: int = 0, low_max: int = 16,
          patch_forward_low_max: int = 0,
          patch_forward_start: int = 0,
          patch_backward_rows: tuple[int, ...] = (),
          patch_backward_low_max: int = 4,
          patch_vertical_backward: bool = False) -> onnx.ModelProto:
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    counter = 0

    def node(op: str, inputs: list[str], prefix: str, **attrs) -> str:
        nonlocal counter
        out = f"{prefix}_{counter}"
        counter += 1
        nodes.append(helper.make_node(op, inputs, [out], **attrs))
        return out

    def init(name: str, value: np.ndarray) -> str:
        inits.append(numpy_helper.from_array(value, name))
        return name

    # Label the active 25x25 crop as color+1.  The dilated 2x2 kernel has one
    # live coefficient and an effective size of 6x6, cheaply cropping 30->25.
    label_w = np.zeros((1, 10, 2, 2), np.float32)
    label_w[:, :, 0, 0] = np.arange(1, 11, dtype=np.float32)
    init("label_w", label_w)
    labels_f = node("Conv", ["input", "label_w"], "labels_f",
                    kernel_shape=[2, 2], dilations=[5, 5])
    labels = node("Cast", [labels_f], "labels", to=TensorProto.UINT8)

    # Pack allowed cells in one exact 24-bit FLOAT32 chunk plus the last bit.
    # Every integer through 2**24 is exactly representable.  Seeds cannot occur
    # in column 24, so their word needs only one 24-bit contraction.
    allowed_channels = np.ones(10, np.float32)
    allowed_channels[8] = 0
    seed_channels = np.ones(10, np.float32)
    seed_channels[[0, 8]] = 0
    chunks = np.zeros((2, 30), np.float32)
    chunks[0, :24] = 2 ** np.arange(24)
    chunks[1, 24] = 1
    seed_powers = np.zeros(30, np.float32)
    seed_powers[:24] = 2 ** np.arange(24)
    init("allowed_channels", allowed_channels)
    init("seed_channels", seed_channels)
    init("chunks", chunks)
    init("seed_powers", seed_powers)
    init("rows25", np.arange(25, dtype=np.int64))
    init("chunk0", np.array(0, np.int64))
    init("chunk1", np.array(1, np.int64))
    init("sh8", np.array(8, np.uint32))
    init("sh16", np.array(16, np.uint32))
    init("sh24", np.array(24, np.uint32))

    def pack_allowed() -> str:
        prefix = "allowed"
        packed_f = node("Einsum", ["input", "allowed_channels", "chunks"], f"{prefix}_f",
                        equation="nchw,c,kw->nhk")
        cropped = node("Gather", [packed_f, "rows25"], f"{prefix}_crop", axis=1)
        packed_u32 = node("Cast", [cropped], f"{prefix}_u32", to=TensorProto.UINT32)
        low = node("Gather", [packed_u32, "chunk0"], f"{prefix}_c0", axis=2)
        high = node("Gather", [packed_u32, "chunk1"], f"{prefix}_c1", axis=2)
        high = node("BitShift", [high, "sh24"], f"{prefix}_s24", direction="LEFT")
        return node("BitwiseOr", [low, high], f"{prefix}_o24")

    allowed = pack_allowed()  # [1,25] UINT32
    seed_f = node("Einsum", ["input", "seed_channels", "seed_powers"], "seed_f",
                  equation="nchw,c,w->nh")
    seed_crop = node("Gather", [seed_f, "rows25"], "seed_crop", axis=1)
    seed = node("Cast", [seed_crop], "seed_u32", to=TensorProto.UINT32)

    # Contiguous-passability masks needed for exact power-of-two propagation
    # toward low bit positions.
    init("sh1", np.array(1, np.uint32))
    init("sh2", np.array(2, np.uint32))
    init("sh4", np.array(4, np.uint32))
    low_shifts = tuple(shift for shift in (1, 2, 4, 8, 16) if shift <= low_max)
    allowed_masks = {1: allowed}
    prior = allowed
    for shift in (1, 2, 4, 8):
        if shift * 2 > low_max:
            break
        shifted = node("BitShift", [prior, f"sh{shift}"], f"am_s{shift}",
                       direction="RIGHT")
        prior = node("BitwiseAnd", [prior, shifted], f"am_{shift * 2}")
        allowed_masks[shift * 2] = prior

    row_ids = [init(f"row_{row}", np.array([row], np.int64)) for row in range(25)]
    a_rows = [node("Gather", [allowed, row_ids[r]], f"a{r}", axis=1) for r in range(25)]
    mask_rows = {
        shift: [node("Gather", [mask, row_ids[r]], f"m{shift}_{r}", axis=1)
                for r in range(25)]
        for shift, mask in allowed_masks.items()
    }
    state = [node("Gather", [seed, row_ids[r]], f"state{r}", axis=1) for r in range(25)]

    def close(row: int, source: str, shifts: tuple[int, ...] = low_shifts) -> str:
        """Exact horizontal closure of ``source`` inside this passable row."""
        a = a_rows[row]
        value = node("BitwiseAnd", [source, a], f"clip{row}")
        added = node("Add", [a, value], f"carry_add{row}")
        changed = node("BitwiseXor", [added, a], f"carry_xor{row}")
        reached = node("BitwiseAnd", [changed, a], f"carry_and{row}")
        value = node("BitwiseOr", [value, reached], f"carry_or{row}")
        for shift in shifts:
            shifted = node("BitShift", [value, f"sh{shift}"], f"low_s{shift}_{row}",
                           direction="RIGHT")
            reached = node("BitwiseAnd", [shifted, mask_rows[shift][row]],
                           f"low_a{shift}_{row}")
            value = node("BitwiseOr", [value, reached], f"low_o{shift}_{row}")
        return value

    for sweep in range(pairs):
        for row in range(patch_forward_start, 25):
            merged = state[row]
            if row:
                merged = node("BitwiseOr", [merged, state[row - 1]], f"fmerge{sweep}_{row}")
            state[row] = close(row, merged)
        for row in range(24, -1, -1):
            merged = state[row]
            if row < 24:
                merged = node("BitwiseOr", [merged, state[row + 1]], f"bmerge{sweep}_{row}")
            state[row] = close(row, merged)
    for sweep in range(extra_forward):
        for row in range(25):
            merged = state[row]
            if row:
                merged = node("BitwiseOr", [merged, state[row - 1]], f"xmerge{sweep}_{row}")
            state[row] = close(row, merged)
    if patch_forward_low_max:
        patch_shifts = tuple(s for s in low_shifts if s <= patch_forward_low_max)
        for row in range(25):
            merged = state[row]
            if row:
                merged = node("BitwiseOr", [merged, state[row - 1]], f"pfmerge_{row}")
            state[row] = close(row, merged, patch_shifts)
    if patch_backward_rows:
        patch_shifts = tuple(s for s in low_shifts if s <= patch_backward_low_max)
        for row in patch_backward_rows:
            merged = state[row]
            if row < 24:
                merged = node("BitwiseOr", [merged, state[row + 1]], f"pbmerge_{row}")
            state[row] = close(row, merged, patch_shifts)
    if patch_vertical_backward:
        for row in range(23, -1, -1):
            vertical = node("BitwiseAnd", [state[row + 1], a_rows[row]], f"pvclip_{row}")
            state[row] = node("BitwiseOr", [state[row], vertical], f"pvmerge_{row}")

    board = node("Concat", state, "board", axis=1)
    init("axes13", np.array([1, 3], np.int64))
    board4 = node("Unsqueeze", [board, "axes13"], "board4")

    # Decode 25 bits through 8/8/8/1 UINT8 chunks.
    init("bits8", np.array(2 ** np.arange(8), np.uint8).reshape(1, 1, 1, 8))
    init("bit1", np.ones((1, 1, 1, 1), np.uint8))
    init("zero_u8", np.array(0, np.uint8))
    decoded = []
    for chunk, shift in enumerate((0, 8, 16, 24)):
        word = board4
        if shift:
            word = node("BitShift", [board4, f"sh{shift}"], f"unpack_s{shift}",
                        direction="RIGHT")
        byte = node("Cast", [word], f"unpack_u8_{chunk}", to=TensorProto.UINT8)
        bits = node("BitwiseAnd", [byte, "bits8" if chunk < 3 else "bit1"],
                    f"unpack_bits_{chunk}")
        decoded.append(node("Greater", [bits, "zero_u8"], f"unpack_bool_{chunk}"))
    reach = node("Concat", decoded, "reach", axis=3)

    # Dynamically identify the two rare colors by checkerboard parity.  The
    # total +/- signed checkerboard sums are twice the even/odd counts.
    init("reduce_hw", np.array([2, 3], np.int64))
    signs = np.where(np.arange(30) % 2 == 0, 1.0, -1.0).astype(np.float32)
    init("row_sign", signs)
    init("col_sign", signs)
    color_mask = np.ones(10, np.float32)
    color_mask[[0, 8]] = 0
    init("color_mask", color_mask)
    total = node("ReduceSum", ["input", "reduce_hw"], "color_total", keepdims=0)
    signed = node("Einsum", ["input", "row_sign", "col_sign"], "color_signed",
                  equation="nchw,h,w->nc")
    even2 = node("Add", [total, signed], "even2")
    odd2 = node("Sub", [total, signed], "odd2")
    even_valid = node("Mul", [even2, "color_mask"], "even_valid")
    odd_valid = node("Mul", [odd2, "color_mask"], "odd_valid")
    even_index = node("ArgMax", [even_valid], "even_index", axis=1, keepdims=1)
    odd_index = node("ArgMax", [odd_valid], "odd_index", axis=1, keepdims=1)
    even_u8 = node("Cast", [even_index], "even_u8", to=TensorProto.UINT8)
    odd_u8 = node("Cast", [odd_index], "odd_u8", to=TensorProto.UINT8)
    init("one_u8", np.array(1, np.uint8))
    even_label = node("Add", [even_u8, "one_u8"], "even_label")
    odd_label = node("Add", [odd_u8, "one_u8"], "odd_label")

    parity = ((np.arange(25)[:, None] + np.arange(25)[None, :]) % 2 == 0)
    init("even_grid", parity.reshape(1, 1, 25, 25))
    paint = node("Where", ["even_grid", even_label, odd_label], "paint")
    filled = node("Where", [reach, paint, labels], "filled")
    init("pads", np.array([0, 0, 0, 0, 0, 0, 5, 5], np.int64))
    padded = node("Pad", [filled, "pads", "zero_u8"], "padded")
    init("label_lut", np.arange(1, 11, dtype=np.uint8).reshape(1, 10, 1, 1))
    nodes.append(helper.make_node("Equal", ["label_lut", padded], ["output"]))

    model = helper.make_model(
        helper.make_graph(
            nodes, "task286_raster_bitset",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
            [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
            inits,
        ),
        opset_imports=[helper.make_opsetid("", 21)], ir_version=10,
    )
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--extra-forward", type=int, default=0)
    ap.add_argument("--low-max", type=int, choices=(1, 2, 4, 8, 16), default=16)
    ap.add_argument("--patch-forward-low-max", type=int, choices=(0, 1, 2, 4, 8, 16), default=0)
    ap.add_argument("--patch-forward-start", type=int, default=0)
    ap.add_argument("--patch-backward-rows", default="")
    ap.add_argument("--patch-backward-low-max", type=int, choices=(1, 2, 4, 8, 16), default=4)
    ap.add_argument("--patch-vertical-backward", action="store_true")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    backward_rows = tuple(int(x) for x in args.patch_backward_rows.split(",") if x)
    onnx.save(build(args.pairs, args.extra_forward, args.low_max,
                    args.patch_forward_low_max, args.patch_forward_start,
                    backward_rows, args.patch_backward_low_max,
                    args.patch_vertical_backward), args.output)
    print(args.output)
