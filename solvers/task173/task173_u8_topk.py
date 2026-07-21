#!/usr/bin/env python3
"""Run all three task173 TopK nodes directly on current UINT8 tensors."""

from pathlib import Path

import onnx

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v282_exact_rolling" / "task173.onnx"
OUT = Path(__file__).with_name("task173_u8_topk.onnx")

model = onnx.load(SRC)
graph = model.graph
replace = {
    "gs": "gf",
    "protof": "proto",
    "poutf": "pout",
    "pcol": "pv",
    "sc": "sv",
    "souter": "cv",
}
removed = set(replace)
for node in list(graph.node):
    if any(name in removed for name in node.output):
        graph.node.remove(node)
for node in graph.node:
    for index, name in enumerate(node.input):
        if name in replace:
            node.input[index] = replace[name]

del graph.value_info[:]
used = {name for node in graph.node for name in node.input if name}
kept = [item for item in graph.initializer if item.name in used]
del graph.initializer[:]
graph.initializer.extend(kept)
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
