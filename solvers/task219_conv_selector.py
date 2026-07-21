#!/usr/bin/env python3
"""Replace task219's four-pattern bank with dynamic cross-correlation.

The four candidate patterns are the base 3x10 bitmap shifted horizontally by
two cells left, one cell left, zero, or one cell right.  ConvInteger evaluates
all four zero-padded dot products in one operation.  A 3x13 padded base and a
dynamic Slice reconstruct the selected shifted pattern without materializing
the 30x4 bank.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v188_pool" / "task219.onnx"
OUTPUT = Path(__file__).resolve().parent / "task219_conv_selector.onnx"


PATTERN_DROP = {
    "sli_61", "con_62", "sli_66", "con_67", "sli_71", "con_72",
    "u78_0", "u78_1", "u78_2", "u78_3", "con_78_i8",
}

MATCHERS = {
    "con_210_target_flat": ("gat_189", "con_210"),
    "con_362_target_flat": ("gat_316", "con_362"),
    "con_514_target_flat": ("gat_468", "con_514_score4"),
    "con_286_target_flat": ("gat_265", "con_286"),
}

MATCHER_DROP = {
    "con_210_score2d", "con_210",
    "con_362_score2d", "con_362",
    "con_514_score2d", "con_514_score4",
    "con_286_score2d", "con_286",
}

SELECTIONS = {
    "gat_213": ("arg_211", "squ_215"),
    "gat_365": ("arg_363", "squ_367"),
    "gat_517": ("arg_515", "squ_519"),
    "gat_289": ("arg_287", "squ_291"),
}

SELECTION_RESHAPES = {"squ_215", "squ_367", "squ_519", "squ_291"}


def matcher_nodes(target: str, score: str) -> list[onnx.NodeProto]:
    tag = score + "_convsel"
    return [
        helper.make_node("Reshape", [target, "shape_1_1_3_10"], [tag + "_target4d"]),
        helper.make_node(
            "ConvInteger",
            [tag + "_target4d", "task219_pattern_kernel"],
            [tag + "_reverse4d"],
            kernel_shape=[3, 10],
            pads=[0, 1, 0, 2],
        ),
        helper.make_node(
            "Reshape", [tag + "_reverse4d", "shape_4_i64"], [tag + "_reverse"]
        ),
        # ConvInteger emits shifts (+1, 0, -1, -2).  Restore the original bank
        # order (-2, -1, 0, +1), including its ArgMax tie ordering.
        helper.make_node("Gather", [tag + "_reverse", "reverse4_i64"], [score]),
    ]


def selection_nodes(index: str, output: str) -> list[onnx.NodeProto]:
    end = output + "_slice_end"
    return [
        helper.make_node("Add", [index, "k_69"], [end]),
        helper.make_node(
            "Slice",
            ["task219_pattern_padded", index, end, "k_11"],
            [output],
        ),
    ]


def main() -> None:
    model = onnx.load(SOURCE)
    rebuilt: list[onnx.NodeProto] = []
    for node in model.graph.node:
        out = node.output[0] if node.output else ""
        if out in PATTERN_DROP or out in MATCHER_DROP or out in SELECTION_RESHAPES:
            continue
        if out == "mul_48":
            rebuilt.append(node)
            rebuilt.extend([
                helper.make_node(
                    "Reshape", ["mul_48", "shape_1_1_3_10"],
                    ["task219_pattern_kernel"],
                ),
                helper.make_node(
                    "Pad", ["mul_48", "pattern_pad_i64"],
                    ["task219_pattern_padded"],
                ),
            ])
            continue
        if out in MATCHERS:
            target, score = MATCHERS[out]
            rebuilt.extend(matcher_nodes(target, score))
            continue
        if out in SELECTIONS:
            index, selected = SELECTIONS[out]
            rebuilt.extend(selection_nodes(index, selected))
            continue
        rebuilt.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    model.graph.initializer.extend([
        numpy_helper.from_array(
            np.asarray([1, 1, 3, 10], dtype=np.int64), "shape_1_1_3_10"
        ),
        numpy_helper.from_array(
            np.asarray([0, 2, 0, 1], dtype=np.int64), "pattern_pad_i64"
        ),
        numpy_helper.from_array(
            np.asarray([3, 2, 1, 0], dtype=np.int64), "reverse4_i64"
        ),
        numpy_helper.from_array(np.asarray([4], dtype=np.int64), "shape_4_i64"),
    ])

    used = {name for node in model.graph.node for name in node.input if name}
    kept = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    fixed_3x10 = {
        "squ_215", "gat_227_updates_clip",
        "squ_367", "squ_367_m", "gat_379_updates_clip",
        "squ_519", "squ_519_m", "gat_531_updates_clip",
        "squ_291", "squ_291_m", "squ_443_m",
        "gat_303_updates_clip", "gat_455_updates_clip",
    }
    for value in model.graph.value_info:
        if value.name not in fixed_3x10:
            continue
        shape = value.type.tensor_type.shape
        del shape.dim[:]
        shape.dim.add().dim_value = 3
        shape.dim.add().dim_value = 10
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
