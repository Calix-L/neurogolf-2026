#!/usr/bin/env python3
"""Match v98 edge-center coverage in the compact task118 implementation."""

from pathlib import Path

import onnx


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task118_compact_full_right_centers.onnx"
OUTPUT = HERE / "task118_compact_baseline_edge_parity.onnx"


def set_pads(node, values):
    attr = next(item for item in node.attribute if item.name == "pads")
    attr.ints[:] = values


def main() -> None:
    model = onnx.load(SOURCE)
    for node in model.graph.node:
        if node.output and node.output[0] in {"s2", "s3"}:
            # Match v98's left padding (center column zero included) while the
            # repaired right padding includes the last legal center column 25.
            set_pads(node, [1, 3, 1, 1])
        elif node.output and node.output[0] == "expanded":
            # score index equals physical center, so a left pad of three keeps
            # the stencil centered.  Total horizontal padding eight preserves
            # the 28-column painted crop.
            set_pads(node, [5, 3, 5, 5])
    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
