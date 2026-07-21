#!/usr/bin/env python3
"""Move selected ONNX initializers to Constant nodes for scorer experiments."""

from __future__ import annotations

import argparse

import onnx
from onnx import helper


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--keep-input", action="append", default=[])
    args = parser.parse_args()

    model = onnx.load(args.source)
    keep = set(args.keep_input)
    constants = []
    retained = []
    for tensor in model.graph.initializer:
        if tensor.name in keep:
            retained.append(tensor)
        else:
            constants.append(
                helper.make_node(
                    "Constant", [], [tensor.name], value=tensor,
                    name=f"constant_{tensor.name}",
                )
            )
    del model.graph.initializer[:]
    model.graph.initializer.extend(retained)
    original = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(constants + original)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, args.output)
    print(f"constants={len(constants)} retained={len(retained)} output={args.output}")


if __name__ == "__main__":
    main()
