#!/usr/bin/env python3
"""Try folding the locator's three scalar Add nodes into one variadic Sum."""

from pathlib import Path

import onnx
from onnx import helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task361_weighted_qconv_locator.onnx"
OUTPUT = HERE / "task361_weighted_qconv_locator_sum.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    removed = {"locator_rc", "locator_base_A", "A"}
    first = next(i for i, node in enumerate(graph.node) if "locator_rc" in node.output)
    rebuilt = []
    for i, node in enumerate(graph.node):
        if any(out in removed for out in node.output):
            if i == first:
                rebuilt.append(helper.make_node(
                    "Sum", ["locator_row16", "locator_col16", "one", "locator_is3_i16"],
                    ["A"], name="locator_A_sum",
                ))
            continue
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
