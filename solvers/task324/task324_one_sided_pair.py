#!/usr/bin/env python3
"""Infer the stripe-dot color and derive the other rare color by subtraction."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v319_safe080_table" / "task324.onnx"
OUTPUT = HERE / "task324_one_sided_pair.onnx"

model = onnx.load(SOURCE)
drop = {
    "m1row", "m1col", "p0rowc", "p0colc", "p0r", "p0c", "pair0",
    "alt1", "p1z", "pair1f", "alt0", "p0z", "pair0f",
}
nodes = []
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    if output in drop:
        continue
    if output == "sum_rare":
        nodes.append(node)
        replacement = onnx.helper.make_node(
            "Sub", ["sum_rare", "pair1"], ["pair0_direct"]
        )
        nodes.append(replacement)
    elif output == "line_color0":
        node.input[1] = "pair0_direct"
        nodes.append(node)
    elif output == "line_color":
        node.input[1] = "pair1"
        nodes.append(node)
    else:
        nodes.append(node)
del model.graph.node[:]
model.graph.node.extend(nodes)

del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
HERE.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
