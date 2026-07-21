#!/usr/bin/env python3
"""Restrict task118 horizontal scoring to generator-legal cross centers."""

from pathlib import Path

import onnx


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task118_compact_full_right_centers.onnx"
OUTPUT = HERE / "task118_compact_legal_centers.onnx"


def set_pads(node, values):
    attr = next(item for item in node.attribute if item.name == "pads")
    attr.ints[:] = values


def main() -> None:
    model = onnx.load(SOURCE)
    for node in model.graph.node:
        if node.output and node.output[0] in {"s2", "s3"}:
            # 7-wide kernel with one pad on either side scores centers 2..W-3,
            # exactly the legal domain for generator arm lengths 2 and 3.
            set_pads(node, [1, 1, 1, 1])
        elif node.output and node.output[0] == "expanded":
            # The score-map origin moved right by one and lost one column.
            # A physical center now has score index c-2 instead of c-1.  Raise
            # the expansion's left pad by one so its painted center stays at c;
            # the right pad keeps the painted crop at 25x28.
            set_pads(node, [5, 5, 5, 5])
    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
