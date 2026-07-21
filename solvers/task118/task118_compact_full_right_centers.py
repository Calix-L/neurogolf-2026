#!/usr/bin/env python3
"""Extend compact task118 scoring through the last legal right-edge center."""

from pathlib import Path

import onnx


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task118_compact_right_edge.onnx"
OUTPUT = HERE / "task118_compact_full_right_centers.onnx"


def set_pads(node, values):
    attr = next(item for item in node.attribute if item.name == "pads")
    attr.ints[:] = values


def main() -> None:
    model = onnx.load(SOURCE)
    # With a 28-column crop, [1,2,1,0] scores centers 1..24.  Right padding 1
    # adds center 25, which is legal for a length-2/3 arm at the grid edge.
    for node in model.graph.node:
        if node.output and node.output[0] in {"s2", "s3"}:
            set_pads(node, [1, 2, 1, 1])
        elif node.output and node.output[0] == "expanded":
            # The score map gained one column; remove one expansion pad so the
            # painted crop remains exactly 25x28.
            set_pads(node, [5, 4, 5, 5])
    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
