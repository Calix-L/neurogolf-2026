#!/usr/bin/env python3
"""Build a semantic-equivalent probe with the banned Compress gate removed."""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/afr1ste_neurogolf-6323-15-controlled-public-artifact/task286.onnx"
OUTPUT = Path(__file__).resolve().parent / "probe_identity_gate.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    compress_index = next(i for i, node in enumerate(nodes) if node.op_type == "Compress")
    compress = nodes[compress_index]
    nodes[compress_index].CopyFrom(
        helper.make_node("Identity", [compress.input[0]], [compress.output[0]], name="static_batch_gate")
    )
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
