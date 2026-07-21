#!/usr/bin/env python3
"""Algebraically compact task101 bitset selectors using supported ops."""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v282_exact_rolling" / "task101.onnx"
OUTPUT = Path(__file__).with_name("task101_bitwise_compact.onnx")


def main() -> None:
    model = onnx.load(SOURCE)
    skip = set()
    for it in range(3):
        p = f"bit_iter{it}"
        skip.update({p + "_validmask", p + "_invalidmask", p + "_safe0", p + "_safe1"})
        for a in range(2):
            q = f"{p}_a{a}"
            skip.update({q + "_inactive", q + "_chosen", q + "_kept"})

    rebuilt = []
    for node in model.graph.node:
        out = node.output[0] if node.output else ""
        if out in skip:
            continue
        if out.endswith("_safe") and out.startswith("bit_iter"):
            p = out[:-5]
            inv = p + "_invalidbit"
            rebuilt.extend([
                helper.make_node("BitwiseXor", [p + "_validu", "bit_one_u32"], [inv], name=inv),
                helper.make_node("BitwiseOr", [p + "_low", inv], [out], name=out),
            ])
            continue
        if out.endswith("_updates") and out.startswith("bit_iter"):
            p = out[:-8]
            delta, chosen = p + "_delta", p + "_selected_delta"
            rebuilt.extend([
                helper.make_node("BitwiseXor", [p + "_old", p + "_cleared"], [delta], name=delta),
                helper.make_node("BitwiseAnd", [delta, p + "_activemask"], [chosen], name=chosen),
                helper.make_node("BitwiseXor", [p + "_old", chosen], [out], name=out),
            ])
            continue
        rebuilt.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    for value in model.graph.value_info:
        if value.name == "src_blue_f":
            value.CopyFrom(helper.make_tensor_value_info(value.name, onnx.TensorProto.FLOAT, [1, 1, 4, 4]))
        elif value.name == "src_blue_b":
            value.CopyFrom(helper.make_tensor_value_info(value.name, onnx.TensorProto.BOOL, [1, 1, 4, 4]))
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
