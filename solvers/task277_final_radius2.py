#!/usr/bin/env python3
"""Bridge one-cell deletion gaps in task277's final label propagation step."""

from pathlib import Path
import onnx

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
model = onnx.load(ROOT / "datasets/zealous9230_neurogolf7300/submission7300+" / "task277.onnx")
graph = model.graph

pool = next(node for node in graph.node if "P4" in node.output)
for attribute in pool.attribute:
    if attribute.name == "kernel_shape": attribute.ints[:] = [5, 5]
    if attribute.name == "pads": attribute.ints[:] = [2, 2, 2, 2]

onnx.checker.check_model(model, full_check=True)
target = HERE / "task277_final_radius2.onnx"
onnx.save(model, target)
print(target)
