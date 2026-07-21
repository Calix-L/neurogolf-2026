#!/usr/bin/env python3
"""Fold task148's validity mask into the fill value instead of its condition."""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v98" / "task148.onnx"
OUTPUT = Path(__file__).resolve().parent / "task148_valid_fill_value.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    rebuilt = []
    for node in graph.node:
        if "fill_top" in node.output:
            continue
        if "label_fill_top" in node.output:
            rebuilt.extend([
                helper.make_node("Mul", ["label_base_top", "eight_u8"],
                                 ["valid_fill_value"], name="valid_fill_value"),
                helper.make_node("Where", ["fill_pre", "valid_fill_value", "label_base_top"],
                                 ["label_fill_top"], name="label_fill_top_folded"),
            ])
            continue
        rebuilt.append(node)
    del graph.node[:]
    graph.node.extend(rebuilt)
    live = {name for node in graph.node for name in (*node.input, *node.output) if name}
    live.update(item.name for item in (*graph.input, *graph.output, *graph.initializer))
    for item in list(graph.value_info):
        if item.name not in live:
            graph.value_info.remove(item)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
