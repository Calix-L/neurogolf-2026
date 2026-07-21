#!/usr/bin/env python3
"""Remove vertical singleton wrappers already supplied by broadcasting."""

from pathlib import Path

import onnx


HERE = Path(__file__).resolve().parent
BASE = HERE / "task092_compact_hpad_direct_expand.onnx"

model = onnx.load(BASE)
kept = []
for node in model.graph.node:
    if node.output[0] in {"vtop", "vbottom", "vcolor"}:
        continue
    if node.output[0] == "vlen":
        node.input[:] = ["r_high_u8", "r_low_u8"]
    node.input[:] = [
        "color" if name == "vcolor" else
        "r_low_u8" if name == "vtop" else name
        for name in node.input
    ]
    kept.append(node)
del model.graph.node[:]
model.graph.node.extend(kept)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
target = HERE / "task092_compact_broadcasts.onnx"
onnx.checker.check_model(model, full_check=True)
onnx.save(model, target)
print(target)
