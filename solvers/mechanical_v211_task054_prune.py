#!/usr/bin/env python3
"""Delete output-unreachable task054 scalar nodes."""
from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v211_pool" / "task054.onnx"
OUTPUT = Path(__file__).resolve().parent / "task054_pruned_unreachable.onnx"

model = onnx.load(SOURCE)
needed = {value.name for value in model.graph.output}
kept = []
for node in reversed(model.graph.node):
    if any(output in needed for output in node.output):
        kept.append(node)
        needed.update(value for value in node.input if value)
kept.reverse()
assert len(model.graph.node) - len(kept) == 4
del model.graph.node[:]
model.graph.node.extend(kept)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
