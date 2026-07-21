#!/usr/bin/env python3
"""Exact task233 compaction without the 512-entry packed sprite table."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v165_task191_saturated" / "task233.onnx"
OUTPUT = Path(__file__).resolve().parent / "task233_bitdecode_blocku8.onnx"


def rotation_weights() -> np.ndarray:
    weights = np.zeros((9, 4), np.int32)
    for i in range(9):
        mask = np.zeros((3, 3), np.uint8)
        mask.flat[i] = 1
        for k in range(4):
            weights[i, k] = 1 << int(np.flatnonzero(np.rot90(mask, k).reshape(-1))[0])
    return weights


def count_weights() -> np.ndarray:
    weights = np.zeros((9, 6), np.uint8)
    for i in range(9):
        r, c = divmod(i, 3)
        weights[i, r] = 1
        weights[i, 3 + c] = 1
    return weights


def main() -> None:
    model = onnx.load(SOURCE)
    rebuilt = []
    skip = {
        "source_top_block_r", "source_top_block_c", "source_top_block_ru",
        "source_top_block_cu", "source_top_block_nd",
        "source_pop", "source_pop_u8_raw", "source_pop4_u8",
        "source_packed_u", "rot_quot", "rot_quot_i32", "rot_codes_i32",
        "source_counts_q", "source_counts_q_u8", "source_counts_u8",
        "source_row_counts",
    }
    for node in model.graph.node:
        out = node.output[0] if node.output else ""
        if out in skip:
            continue
        if out == "source_top_block_r":
            continue
        if out == "source_top_idx":
            rebuilt.extend([
                helper.make_node("Cast", ["source_top_block"], ["block_u8"], to=TensorProto.UINT8),
                helper.make_node("Div", ["block_u8", "seven_u8_direct"], ["block_r_u8"]),
                helper.make_node("Mod", ["block_u8", "seven_u8_direct"], ["block_c_u8"], fmod=0),
                helper.make_node("Unsqueeze", ["block_r_u8", "ax1u"], ["block_ru_u8"]),
                helper.make_node("Unsqueeze", ["block_c_u8", "ax1u"], ["block_cu_u8"]),
                helper.make_node(
                    "Concat", ["zeros52_u8_direct", "block_ru_u8", "block_cu_u8"],
                    ["block_nd_u8"], axis=1,
                ),
                helper.make_node("Cast", ["block_nd_u8"], ["source_top_block_nd"], to=TensorProto.INT64),
                node,
            ])
            continue
        if out == "source_packed":
            rebuilt.extend([
                helper.make_node("Unsqueeze", ["source_code", "ax1u"], ["source_code_u"]),
                helper.make_node("Div", ["source_code_u", "bit_div_i32"], ["source_bit_q"]),
                helper.make_node("Mod", ["source_bit_q", "two_i32_direct"], ["source_bits_i32"], fmod=0),
                helper.make_node("Cast", ["source_bits_i32"], ["source_bits_u8"], to=TensorProto.UINT8),
                helper.make_node("MatMul", ["source_bits_i32", "rot_weights_i32"], ["rot_codes_i32"]),
                helper.make_node("MatMulInteger", ["source_bits_u8", "count_weights_u8"], ["source_counts_i32"]),
                helper.make_node("Cast", ["source_counts_i32"], ["source_counts_u8"], to=TensorProto.UINT8),
                helper.make_node("Gather", ["source_counts_u8", "offs3_i32"], ["source_row_counts"], axis=1),
                helper.make_node("Gather", ["source_row_counts", "inactive_idx_i32"], ["source_pop_r0"], axis=1),
                helper.make_node("Gather", ["source_row_counts", "one_i"], ["source_pop_r1"], axis=1),
                helper.make_node("Gather", ["source_row_counts", "two_i32_direct"], ["source_pop_r2"], axis=1),
                helper.make_node("Add", ["source_pop_r0", "source_pop_r1"], ["source_pop_r01"]),
                helper.make_node("Add", ["source_pop_r01", "source_pop_r2"], ["source_pop4_u8"]),
            ])
            continue
        if out == "dynamic_pads":
            node.input[:] = ["starts_prefix", "pad_h", "pad_w"]
        elif out == "grid30":
            node.input[:] = ["core", "dynamic_pads", "invalid_u8", "spatial_axes_direct"]
        elif out == "source_row_counts":
            node.input[1] = "offs3_i32"
        rebuilt.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    model.graph.initializer.extend([
        numpy_helper.from_array(np.asarray(7, np.uint8), "seven_u8_direct"),
        numpy_helper.from_array(np.zeros((5, 2), np.uint8), "zeros52_u8_direct"),
        numpy_helper.from_array((1 << np.arange(9)).astype(np.int32), "bit_div_i32"),
        numpy_helper.from_array(np.asarray(2, np.int32), "two_i32_direct"),
        numpy_helper.from_array(rotation_weights(), "rot_weights_i32"),
        numpy_helper.from_array(count_weights(), "count_weights_u8"),
        numpy_helper.from_array(np.asarray([2, 3], np.int64), "spatial_axes_direct"),
    ])
    used = {x for node in model.graph.node for x in node.input if x}
    kept = [x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model.graph.value_info.extend([
        helper.make_tensor_value_info("black_crop", TensorProto.FLOAT, [1, 1, 3, 3]),
        helper.make_tensor_value_info("grid30", TensorProto.UINT8, [1, 1, 30, 30]),
    ])
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
