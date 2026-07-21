#!/usr/bin/env python3
"""Build presence-clamp ablations on top of the exact rank-2 task383 graph."""

from pathlib import Path
import onnx

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task383_rank2_sparse.onnx"

for removed in [("Ich",), ("boxp",), ("Ich", "boxp")]:
    model = onnx.load(SOURCE)
    graph = model.graph
    replace = {}
    for node in graph.node:
        if node.output and node.output[0] in removed:
            replace[node.output[0]] = node.input[0]
    for node in graph.node:
        node.input[:] = [replace.get(name, name) for name in node.input]
    kept = [node for node in graph.node if not (node.output and node.output[0] in removed)]
    del graph.node[:]
    graph.node.extend(kept)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    out = HERE / ("task383_no_" + "_".join(removed) + ".onnx")
    onnx.save(model, out)
    print(out)
