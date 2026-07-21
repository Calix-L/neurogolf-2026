#!/usr/bin/env python3
"""Build the exact current-baseline no-solid anchor ablation for task158."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v181_pool" / "task158.onnx"
TARGET = Path(__file__).resolve().parent / "task158_no_solid.onnx"

model = onnx.load(SOURCE)
graph = model.graph
for node in list(graph.node):
    if any(name in {"nbfull", "kcand"} for name in node.output):
        graph.node.remove(node)
for node in graph.node:
    for index, name in enumerate(node.input):
        if name == "kcand":
            node.input[index] = "keyany"

kept_vi = [item for item in graph.value_info if item.name not in {"nbfull", "kcand"}]
del graph.value_info[:]
graph.value_info.extend(kept_vi)

used = {name for node in graph.node for name in node.input if name}
kept = [item for item in graph.initializer if item.name in used]
del graph.initializer[:]
graph.initializer.extend(kept)
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, TARGET)
print(TARGET)
