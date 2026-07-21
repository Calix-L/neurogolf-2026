#!/usr/bin/env python3
"""Run task173 TopK nodes directly on uint8 tensors and remove round-trip casts."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v182_pool" / "task173.onnx"
HERE = Path(__file__).resolve().parent
TARGET = HERE / "task173_topk_uint8.onnx"

model = onnx.load(SOURCE)
graph = model.graph
replace = {
    "gs": "gf_normal",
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
HERE.mkdir(parents=True, exist_ok=True)
onnx.save(model, TARGET)
print(TARGET)
