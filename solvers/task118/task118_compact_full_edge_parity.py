#!/usr/bin/env python3
"""Match v98's complete score-map boundary domain in compact task118."""

from pathlib import Path

import onnx


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task118_compact_baseline_edge_parity.onnx"
OUTPUT = HERE / "task118_compact_full_edge_parity.onnx"


def set_pads(node, values):
    attr = next(item for item in node.attribute if item.name == "pads")
    attr.ints[:] = values


def main() -> None:
    model = onnx.load(SOURCE)
    for node in model.graph.node:
        if node.output and node.output[0] in {"s2", "s3"}:
            # v98 scores every location of the 25x28 crop, including padded
            # edge centers.  Horizontal right pad one is required because the
            # compact crop itself is shifted relative to the old 30-wide map.
            set_pads(node, [3, 3, 3, 1])
        elif node.output and node.output[0] == "expanded":
            # Score indices now equal physical row/column coordinates.  Kernel
            # radius-three padding therefore preserves the 25x28 crop exactly.
            set_pads(node, [3, 3, 3, 5])
    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
