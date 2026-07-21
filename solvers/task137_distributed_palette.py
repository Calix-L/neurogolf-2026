#!/usr/bin/env python3
"""Distribute task137's palette comparison through the final scalar Where."""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v196_pool" / "task137.onnx"
OUTPUT = Path(__file__).resolve().parent / "task137_distributed_palette.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    rebuilt = []
    for node in graph.node:
        if "color_plane" in node.output:
            rebuilt.extend([
                helper.make_node(
                    "Equal", ["A_col", "levels_u8"], ["A_onehot"],
                    name="palette_A_branch",
                ),
                helper.make_node(
                    "Equal", ["B_row", "levels_u8"], ["B_onehot"],
                    name="palette_B_branch",
                ),
                helper.make_node(
                    "Where", ["ge", "A_onehot", "B_onehot"], ["output"],
                    name="oriented_palette_output",
                ),
            ])
        elif "output" in node.output:
            continue
        else:
            rebuilt.append(node)
    del graph.node[:]
    graph.node.extend(rebuilt)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
