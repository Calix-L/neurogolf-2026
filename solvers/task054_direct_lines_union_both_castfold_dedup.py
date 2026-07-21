#!/usr/bin/env python3
"""Reuse task054's existing UINT8 zero in the cast-folded direct painter."""

from pathlib import Path

import onnx


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task054_direct_lines_union_both_castfold.onnx"
TARGET = HERE / "task054_direct_lines_union_both_castfold_dedup.onnx"

model = onnx.load(SOURCE)
graph = model.graph
for node in graph.node:
    node.input[:] = ["safe_name_2" if name == "direct_v_zero" else name
                     for name in node.input]
for initializer in list(graph.initializer):
    if initializer.name == "direct_v_zero":
        graph.initializer.remove(initializer)

del graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, TARGET)
print(TARGET)
