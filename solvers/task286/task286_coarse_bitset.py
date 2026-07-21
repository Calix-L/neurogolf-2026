#!/usr/bin/env python3
"""Task286 solver on the generator's 13x13 parity-lattice graph."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent


def build(pairs: int = 3) -> onnx.ModelProto:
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

    # Crop and label the active 25x25 region.
    label_w = np.zeros((1, 10, 2, 2), np.float32)
    label_w[:, :, 0, 0] = np.arange(1, 11, dtype=np.float32)
    init("label_w", label_w)
    labels_f = node("Conv", ["input", "label_w"], "labels_f",
                    kernel_shape=[2, 2], dilations=[5, 5])
    labels = node("Cast", [labels_f], "labels", to=TensorProto.UINT8)

    allowed_channels = np.ones(10, np.float32)
    allowed_channels[8] = 0
    seed_channels = np.ones(10, np.float32)
    seed_channels[[0, 8]] = 0
    init("allowed_channels", allowed_channels)
    init("seed_channels", seed_channels)
    init("rows25", np.arange(25, dtype=np.int64))
    init("chunk0", np.array(0, np.int64))
    init("chunk1", np.array(1, np.int64))
    init("sh1", np.array(1, np.uint32))
    init("sh2", np.array(2, np.uint32))
    init("sh4", np.array(4, np.uint32))
    init("sh8", np.array(8, np.uint32))
    init("sh16", np.array(16, np.uint32))
    init("sh24", np.array(24, np.uint32))

    # A full-width word is retained only for the final intersection/render.
    chunks = np.zeros((2, 30), np.float32)
    chunks[0, :24] = 2 ** np.arange(24)
    chunks[1, 24] = 1
    init("chunks", chunks)
    af = node("Einsum", ["input", "allowed_channels", "chunks"], "af",
              equation="nchw,c,kw->nhk")
    af = node("Gather", [af, "rows25"], "af_crop", axis=1)
    au = node("Cast", [af], "af_u32", to=TensorProto.UINT32)
    alo = node("Gather", [au, "chunk0"], "af_lo", axis=2)
    ahi = node("Gather", [au, "chunk1"], "af_hi", axis=2)
    ahi = node("BitShift", [ahi, "sh24"], "af_hi_s", direction="LEFT")
    allowed_full = node("BitwiseOr", [alo, ahi], "allowed_full")

    # The lattice node parity is the complement of the one parity class with
    # zero non-wall cells. Padding contributes zero because input is one-hot.
    pr = np.zeros((4, 30), np.float32)
    pc = np.zeros((4, 30), np.float32)
    for k in range(4):
        pr[k, (k // 2)::2] = 1
        pc[k, (k % 2)::2] = 1
    init("parity_rows", pr)
    init("parity_cols", pc)
    counts = node("Einsum", ["input", "allowed_channels", "parity_rows", "parity_cols"],
                  "parity_counts", equation="nchw,c,kh,kw->nk")
    empty = node("ArgMin", [counts], "empty_class", axis=1, keepdims=0)
    init("two_i64", np.array(2, np.int64))
    init("one_i64", np.array(1, np.int64))
    rz = node("Div", [empty, "two_i64"], "rz")
    cz = node("Mod", [empty, "two_i64"], "cz")
    rmod_v = node("Sub", ["one_i64", rz], "rmod_v")
    cmod_v = node("Sub", ["one_i64", cz], "cmod_v")
    init("axis0", np.array([0], np.int64))
    rmod = node("Squeeze", [rmod_v, "axis0"], "rmod")
    cmod = node("Squeeze", [cmod_v, "axis0"], "cmod")
    inv_c = node("Sub", ["one_i64", cmod], "inv_c")
    init("zero_u32", np.array(0, np.uint32))
    init("allones_u32", np.array(0xFFFFFFFF, np.uint32))
    rmod_u32 = node("Cast", [rmod], "rmod_u32", to=TensorProto.UINT32)
    cmod_u32 = node("Cast", [cmod], "cmod_u32", to=TensorProto.UINT32)
    rmask = node("Sub", ["zero_u32", rmod_u32], "rmask")
    cmask = node("Sub", ["zero_u32", cmod_u32], "cmask")
    rinv = node("BitwiseXor", [rmask, "allones_u32"], "rinv")
    cinv = node("BitwiseXor", [cmask, "allones_u32"], "cinv")

    def select_u32(mask: str, inv: str, when1: str, when0: str, prefix: str) -> str:
        one = node("BitwiseAnd", [when1, mask], f"{prefix}_one")
        zero = node("BitwiseAnd", [when0, inv], f"{prefix}_zero")
        return node("BitwiseOr", [one, zero], prefix)

    # Pack the two column parities into independent 13-bit words for every
    # physical row. Dynamic gathers select node columns and edge columns.
    colpowers = np.zeros((2, 30), np.float32)
    colpowers[0, 0:26:2] = 2 ** np.arange(13)
    colpowers[1, 1:27:2] = 2 ** np.arange(13)
    init("colpowers", colpowers)

    def parity_words(channels: str, prefix: str) -> str:
        value = node("Einsum", ["input", channels, "colpowers"], f"{prefix}_f",
                     equation="nchw,c,kw->nhk")
        return node("Cast", [value], f"{prefix}_u32", to=TensorProto.UINT32)

    ap = parity_words("allowed_channels", "ap")
    sp = parity_words("seed_channels", "sp")
    node_rows = np.stack((np.arange(0, 26, 2), np.arange(1, 27, 2))).astype(np.int64)
    edge_rows = np.stack((np.arange(1, 27, 2), np.arange(2, 28, 2))).astype(np.int64)
    init("node_row_choices", node_rows)
    init("edge_row_choices", edge_rows)
    nr = node("Gather", ["node_row_choices", rmod], "node_rows", axis=0)
    er = node("Gather", ["edge_row_choices", rmod], "edge_rows", axis=0)

    def select_rows(words: str, col_index: str, rows: str, prefix: str) -> str:
        value = node("Gather", [words, col_index], f"{prefix}_col", axis=2)
        return node("Gather", [value, rows], f"{prefix}_rows", axis=1)

    allowed = select_rows(ap, cmod, nr, "node_allowed")
    seed = select_rows(sp, cmod, nr, "node_seed")
    hedge = select_rows(ap, inv_c, nr, "hedge_raw")
    hedge_r = node("BitShift", [hedge, "sh1"], "hedge_r", direction="RIGHT")
    hedge = select_u32(cmask, cinv, hedge_r, hedge, "hedge")
    vedge = select_rows(ap, cmod, er, "vedge")

    # Edge runs, rather than adjacent node occupancy, define horizontal
    # components. Power-of-two masks permit exact low-direction closure.
    edge_masks = {1: hedge}
    prior = hedge
    for shift in (1, 2, 4, 8):
        shifted = node("BitShift", [prior, f"sh{shift}"], f"em_s{shift}",
                       direction="RIGHT")
        prior = node("BitwiseAnd", [prior, shifted], f"em_{shift * 2}")
        edge_masks[shift * 2] = prior

    row_ids = [init(f"row_{r}", np.array([r], np.int64)) for r in range(13)]
    a_rows = [node("Gather", [allowed, row_ids[r]], f"a{r}", axis=1) for r in range(13)]
    h_rows = [node("Gather", [hedge, row_ids[r]], f"h{r}", axis=1) for r in range(13)]
    v_rows = [node("Gather", [vedge, row_ids[r]], f"v{r}", axis=1) for r in range(13)]
    m_rows = {
        s: [node("Gather", [m, row_ids[r]], f"m{s}_{r}", axis=1) for r in range(13)]
        for s, m in edge_masks.items()
    }
    state = [node("Gather", [seed, row_ids[r]], f"s{r}", axis=1) for r in range(13)]

    def close(row: int, source: str) -> str:
        value = node("BitwiseAnd", [source, a_rows[row]], f"clip{row}")
        added = node("Add", [h_rows[row], value], f"carry_add{row}")
        changed = node("BitwiseXor", [added, h_rows[row]], f"carry_xor{row}")
        reached_e = node("BitwiseAnd", [changed, h_rows[row]], f"carry_edge{row}")
        reached = node("BitShift", [reached_e, "sh1"], f"carry_node{row}", direction="LEFT")
        value = node("BitwiseOr", [value, reached], f"carry_or{row}")
        for shift in (1, 2, 4, 8, 16):
            shifted = node("BitShift", [value, f"sh{shift}"], f"low_s{shift}_{row}",
                           direction="RIGHT")
            reached = node("BitwiseAnd", [shifted, m_rows[shift][row]], f"low_a{shift}_{row}")
            value = node("BitwiseOr", [value, reached], f"low_o{shift}_{row}")
        return value

    for sweep in range(pairs):
        for row in range(13):
            merged = state[row]
            if row:
                vertical = node("BitwiseAnd", [state[row - 1], v_rows[row - 1]],
                                f"fv{sweep}_{row}")
                merged = node("BitwiseOr", [merged, vertical], f"fm{sweep}_{row}")
            state[row] = close(row, merged)
        for row in range(12, -1, -1):
            merged = state[row]
            if row < 12:
                vertical = node("BitwiseAnd", [state[row + 1], v_rows[row]],
                                f"bv{sweep}_{row}")
                merged = node("BitwiseOr", [merged, vertical], f"bm{sweep}_{row}")
            state[row] = close(row, merged)

    coarse = node("Concat", state, "coarse", axis=1)

    # Insert zero bits to map coarse columns back to physical columns.
    init("spread_m8", np.array(0x00FF00FF, np.uint32))
    init("spread_m4", np.array(0x0F0F0F0F, np.uint32))
    init("spread_m2", np.array(0x33333333, np.uint32))
    init("spread_m1", np.array(0x55555555, np.uint32))
    spread = coarse
    for shift, mask in ((8, "spread_m8"), (4, "spread_m4"),
                        (2, "spread_m2"), (1, "spread_m1")):
        shifted = node("BitShift", [spread, f"sh{shift}"], f"spread_s{shift}", direction="LEFT")
        spread = node("BitwiseOr", [spread, shifted], f"spread_o{shift}")
        spread = node("BitwiseAnd", [spread, mask], f"spread_a{shift}")
    spread_c1 = node("BitShift", [spread, "sh1"], "spread_c1", direction="LEFT")
    node_bits = select_u32(cmask, cinv, spread_c1, spread, "node_bits")
    left = node("BitShift", [node_bits, "sh1"], "dilate_l", direction="LEFT")
    right = node("BitShift", [node_bits, "sh1"], "dilate_r", direction="RIGHT")
    node_dil = node("BitwiseOr", [node_bits, left], "dilate_o1")
    node_dil = node("BitwiseOr", [node_dil, right], "dilate_o2")

    # Physical node rows include horizontal corridors; between rows include
    # vertical corridors. Two static layouts are selected by row parity.
    nrows = [node("Gather", [node_dil, row_ids[r]], f"outn{r}", axis=1) for r in range(13)]
    ebits = []
    for r in range(12):
        both = node("BitwiseOr", [nrows[r], nrows[r + 1]], f"outeo{r}")
        ebits.append(both)
    init("zero_word", np.zeros((1, 1), np.uint32))
    layout0: list[str] = []
    layout1: list[str] = ["zero_word"]
    for r in range(13):
        layout0.append(nrows[r])
        if r < 12:
            layout0.append(ebits[r])
            layout1.extend((nrows[r], ebits[r]))
    physical0 = node("Concat", layout0, "physical0", axis=1)
    physical1 = node("Concat", layout1, "physical1", axis=1)
    physical = select_u32(rmask, rinv, physical1, physical0, "physical")
    board = node("BitwiseAnd", [physical, allowed_full], "board")

    # Decode 25 bits through 8/8/8/1 UINT8 chunks.
    init("axes13", np.array([1, 3], np.int64))
    board4 = node("Unsqueeze", [board, "axes13"], "board4")
    init("bits8", np.array(2 ** np.arange(8), np.uint8).reshape(1, 1, 1, 8))
    init("bit1", np.ones((1, 1, 1, 1), np.uint8))
    init("zero_u8", np.array(0, np.uint8))
    decoded = []
    for chunk, shift in enumerate((0, 8, 16, 24)):
        word = board4
        if shift:
            word = node("BitShift", [board4, f"sh{shift}"], f"unpack_s{shift}", direction="RIGHT")
        byte = node("Cast", [word], f"unpack_u8_{chunk}", to=TensorProto.UINT8)
        bits = node("BitwiseAnd", [byte, "bits8" if chunk < 3 else "bit1"], f"unpack_bits_{chunk}")
        decoded.append(node("Greater", [bits, "zero_u8"], f"unpack_bool_{chunk}"))
    reach = node("Concat", decoded, "reach", axis=3)

    # Identify the two checkerboard colors and render labels.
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
        helper.make_graph(nodes, "task286_coarse_bitset",
                          [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
                          [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])], inits),
        opset_imports=[helper.make_opsetid("", 21)], ir_version=10)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--output", type=Path, default=HERE / "task286_coarse_p3.onnx")
    args = ap.parse_args()
    onnx.save(build(args.pairs), args.output)
    print(args.output)
