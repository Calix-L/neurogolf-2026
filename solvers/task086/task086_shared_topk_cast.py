#!/usr/bin/env python3
"""Share task086's duplicate TopK index cast."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v176_pool" / "task086.onnx"
OUTPUT = Path(__file__).resolve().parent / "task086_shared_topk_cast.onnx"

model = onnx.load(SOURCE)

nodes = []
for node in model.graph.node:
    if node.output and node.output[0] == "ti__pre_index_narrow_1":
        continue
    if node.op_type == "Gather" and node.output == ["c0_u8"]:
        node.input[0] = "ti__pre_index_narrow"
    nodes.append(node)

del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.value_info[:]

onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
