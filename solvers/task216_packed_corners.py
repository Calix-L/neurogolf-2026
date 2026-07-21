#!/usr/bin/env python3
"""Pack task216's 20x20 corner mask into 60 UINT8 bitsets."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "tmp_v282_exact_rolling" / "task216.onnx"
TARGET = HERE / "task216_packed_corners.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    nodes = [deepcopy(x) for x in old[:3]]
    nodes += [
        helper.make_node(
            "QLinearConv",
            ["cmap", "x_scale", "x_zp", "corner_pack_w", "x_scale", "x_zp",
             "x_scale", "x_zp"],
            ["corner_words"], kernel_shape=[1, 4], strides=[1, 4],
            pads=[0, 0, 0, 0],
        ),
        helper.make_node("Flatten", ["corner_words"], ["corner_flat"]),
    ]

    current = "corner_flat"
    row_parts, col_parts = [], []
    for i in range(4):
        idx64 = f"pc_idx64_{i}"
        byte = f"pc_byte_{i}"
        bits = f"pc_bits_{i}"
        bit64 = f"pc_bit64_{i}"
        idx32 = f"pc_idx32_{i}"
        bit32 = f"pc_bit32_{i}"
        row = f"pc_row_{i}"
        chunk = f"pc_chunk_{i}"
        colbase = f"pc_colbase_{i}"
        col = f"pc_col_{i}"
        nodes += [
            helper.make_node("ArgMax", [current], [idx64], axis=1, keepdims=1),
            helper.make_node("GatherElements", [current, idx64], [byte], axis=1),
            helper.make_node("GreaterOrEqual", [byte, "corner_powers"], [f"pc_ge_{i}"]),
            helper.make_node("Where", [f"pc_ge_{i}", "corner_powers", "x_zp"], [bits]),
            helper.make_node("ArgMax", [bits], [bit64], axis=1, keepdims=1),
            helper.make_node("Cast", [idx64], [idx32], to=TensorProto.INT32),
            helper.make_node("Cast", [bit64], [bit32], to=TensorProto.INT32),
            helper.make_node("Div", [idx32, "five_i32"], [row]),
            helper.make_node("Mod", [idx32, "five_i32"], [chunk]),
            helper.make_node("Mul", [chunk, "four_i32"], [colbase]),
            helper.make_node("Add", [colbase, bit32], [col]),
        ]
        row_parts.append(row)
        col_parts.append(col)
        if i != 3:
            nxt = f"pc_flat_{i + 1}"
            nodes += [
                helper.make_node("ScatterElements", [current, idx64, "zero11"], [nxt], axis=1),
            ]
            current = nxt

    nodes += [
        helper.make_node("Concat", row_parts, ["rows14"], axis=1),
        helper.make_node("Concat", col_parts, ["cols14"], axis=1),
        helper.make_node("Squeeze", ["rows14"], ["rows"], axes=[0]),
        helper.make_node("Squeeze", ["cols14"], ["cols"], axes=[0]),
    ]
    tail_start = next(i for i, node in enumerate(old) if "row_cands" in node.output)
    nodes += [deepcopy(x) for x in old[tail_start:]]

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend([
        numpy_helper.from_array(
            np.array([1, 2, 4, 8], np.uint8).reshape(1, 1, 1, 4),
            "corner_pack_w",
        ),
        numpy_helper.from_array(
            np.array([1, 2, 4, 8], np.uint8).reshape(1, 4),
            "corner_powers",
        ),
        numpy_helper.from_array(np.array(5, np.int32), "five_i32"),
        numpy_helper.from_array(np.array(4, np.int32), "four_i32"),
        numpy_helper.from_array(np.zeros((1, 1), np.uint8), "zero11"),
    ])
    used = {x for n in nodes for x in n.input if x}
    kept = [deepcopy(x) for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    produced = {x for node in nodes for x in node.output if x}
    kept_vi = [deepcopy(x) for x in model.graph.value_info if x.name in produced]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, TARGET)
    print(TARGET)


if __name__ == "__main__":
    main()
