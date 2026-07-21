#!/usr/bin/env python3
"""Remove the batch-one Compress gate from the compact semantic task204 graph."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "datasets/afr1ste_neurogolf-6323-15-controlled-public-artifact/task204.onnx"
OUT = Path(__file__).with_name("task204_semantic.onnx")

model = onnx.load(SRC)
nodes = list(model.graph.node[4:])
for node in nodes:
    for i, name in enumerate(node.input):
        if name == "input_compress_batch_gate":
            node.input[i] = "input"
del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.initializer[:]
del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
