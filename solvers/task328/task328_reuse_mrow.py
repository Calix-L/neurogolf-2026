#!/usr/bin/env python3
"""Reuse chosen penalized side distance as winning column distance."""

from pathlib import Path
import onnx

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task328_corner_scalar.onnx"
OUTPUT = HERE / "task328_corner_scalar_reuse.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    drop = {"top_cpr", "bot_cpr"}
    replacements = {"top_cpr": "top_mrow", "bot_cpr": "bot_mrow"}
    nodes = []
    for node in model.graph.node:
        if node.output and node.output[0] in drop:
            continue
        node.input[:] = [replacements.get(x, x) for x in node.input]
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
