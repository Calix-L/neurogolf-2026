#!/usr/bin/env python3
"""Probe direct vertical lanes with ordinary ScatterElements overwrite."""

from pathlib import Path
import onnx

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
model = onnx.load(ROOT / "tmp_v94" / "task092.onnx")
graph = model.graph
del graph.value_info[:]

remove_outputs = {f"safe_name_{index}" for index in range(77, 86)}
for node in list(graph.node):
    if remove_outputs.intersection(node.output):
        graph.node.remove(node)

rewrites = {
    "safe_name_83": "safe_name_74",
    "safe_name_84": "safe_name_75",
    "safe_name_85": "safe_name_73",
    "safe_name_82": "safe_name_76",
}
for node in graph.node:
    for index, name in enumerate(node.input):
        if name in rewrites:
            node.input[index] = rewrites[name]

unused = next(value for value in graph.initializer if value.name == "safe_name_10")
graph.initializer.remove(unused)
onnx.checker.check_model(model, full_check=True)
target = HERE / "task092_direct_vertical_none.onnx"
onnx.save(model, target)
print(target)
