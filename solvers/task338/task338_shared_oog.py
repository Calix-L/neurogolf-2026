#!/usr/bin/env python3
"""Share task338's square out-of-grid code between rows and columns."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v175_fastbatch" / "task338.onnx"
OUTPUT = Path(__file__).resolve().parent / "task338_shared_oog.onnx"

model = onnx.load(SOURCE)
nodes = []
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    if output in {"valid_rows", "row_oog"}:
        continue
    nodes.append(node)
    if output == "col_oog":
        nodes.append(
            onnx.helper.make_node(
                "Transpose", ["col_oog"], ["row_oog"], perm=[0, 1, 3, 2]
            )
        )
del model.graph.node[:]
model.graph.node.extend(nodes)

kept = [item for item in model.graph.initializer if item.name != "row_grid30"]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
