#!/usr/bin/env python3
"""Compact task101 UINT32 bitset selection chains with Where."""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v282_exact_rolling" / "task101.onnx"
OUTPUT = Path(__file__).with_name("task101_where_compact.onnx")


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = []
    skip = set()

    # Six anchor-clearing chains choose a cleared word on active magnification
    # rows and the original word otherwise. Where expresses that operation
    # directly for UINT32.
    for iteration in range(3):
        for anchor in range(2):
            p = f"bit_iter{iteration}_a{anchor}"
            skip.update(
                {
                    p + "_activeu",
                    p + "_activemask",
                    p + "_inactive",
                    p + "_chosen",
                    p + "_kept",
                }
            )

    # The least-set-bit logarithm needs word=1 for an empty optional third
    # sprite. A typed Where replaces the mask-composition chain.
    for iteration in range(3):
        p = f"bit_iter{iteration}"
        skip.update(
            {
                p + "_validu",
                p + "_validmask",
                p + "_invalidmask",
                p + "_safe0",
                p + "_safe1",
            }
        )

    for node in model.graph.node:
        output = node.output[0] if node.output else ""
        if output in skip:
            continue
        if output.endswith("_updates") and output.startswith("bit_iter"):
            p = output[: -len("_updates")]
            nodes.append(
                helper.make_node(
                    "Where",
                    [p + "_active", p + "_cleared", p + "_old"],
                    [output],
                    name=output,
                )
            )
            continue
        if output.endswith("_safe") and output.startswith("bit_iter"):
            p = output[: -len("_safe")]
            nodes.append(
                helper.make_node(
                    "Where",
                    [p + "_valid", p + "_low", "bit_one_u32"],
                    [output],
                    name=output,
                )
            )
            continue
        nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    # Dynamic Slice has fixed runtime extent and needs the same trusted static
    # annotations as the source candidate.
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
