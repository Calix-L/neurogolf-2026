#!/usr/bin/env python3
"""Fuse task219's optional-stamp scalar and row-validity masks."""

from copy import deepcopy
from pathlib import Path

import onnx
from onnx import TensorProto, helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task219_reverse_argmax_i8idx.onnx"
OUTPUT = HERE / "task219_i8idx_fused_masks.onnx"

STAMP = {
    "gat_379_updates_clip": ("squ_367", "red_312", "gat_379_valid_b", "squ_367_m", "gat_379_valid_2d"),
    "gat_531_updates_clip": ("squ_519", "red_464", "gat_531_valid_b", "squ_519_m", "gat_531_valid_2d"),
    "gat_303_updates_clip": ("squ_291", "red_236", "gat_303_valid_b", "squ_291_m", "gat_303_valid_2d"),
    "gat_455_updates_clip": ("squ_291", "red_388", "gat_455_valid_b", "squ_443_m", "gat_455_valid_2d"),
}


def main() -> None:
    model = onnx.load(SOURCE)
    drop = {x for spec in STAMP.values() for x in spec[3:]}
    nodes = []
    for node in model.graph.node:
        out = node.output[0] if node.output else ""
        if out in drop:
            continue
        if out in STAMP:
            pattern, flag, valid, _, _ = STAMP[out]
            tag = out + "_active"
            nodes.extend([
                helper.make_node("Cast", [flag], [tag + "_flag_b"], to=TensorProto.BOOL),
                helper.make_node("And", [valid, tag + "_flag_b"], [tag + "_rows_b"]),
                helper.make_node("Unsqueeze", [tag + "_rows_b", "k_11"], [tag + "_2d"]),
                helper.make_node("Where", [tag + "_2d", pattern, "zero_u8"], [out]),
            ])
        else:
            nodes.append(deepcopy(node))

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    fixed_3x10 = {
        "squ_215", "gat_227_updates_clip", "squ_367", "gat_379_updates_clip",
        "squ_519", "gat_531_updates_clip", "squ_291", "gat_303_updates_clip",
        "gat_455_updates_clip",
    }
    for value in model.graph.value_info:
        if value.name in fixed_3x10:
            shape = value.type.tensor_type.shape
            del shape.dim[:]
            shape.dim.add().dim_value = 3
            shape.dim.add().dim_value = 10
        elif value.name == "all_scatter_updates":
            shape = value.type.tensor_type.shape
            del shape.dim[:]
            shape.dim.add().dim_value = 15
            shape.dim.add().dim_value = 10
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
