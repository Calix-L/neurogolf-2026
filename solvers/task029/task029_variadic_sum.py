#!/usr/bin/env python3
"""Fold 2*(sqrt_row+sqrt_col) into one variadic Sum for task029."""

from pathlib import Path

import onnx


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task029_compact_geometry.onnx"
OUTPUT = HERE / "task029_variadic_sum.onnx"

model = onnx.load(SOURCE)
nodes = []
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    if output == "sum_sqrt":
        node = onnx.helper.make_node(
            "Sum",
            ["sqrt_row", "sqrt_row", "sqrt_col", "sqrt_col"],
            ["two_sqrt"],
        )
    elif output == "two_sqrt":
        continue
    nodes.append(node)
del model.graph.node[:]
model.graph.node.extend(nodes)

used = {name for node in model.graph.node for name in node.input}
kept = [item for item in model.graph.initializer if item.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
