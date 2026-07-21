#!/usr/bin/env python3
"""Use the [1,1] selected-turn tensor directly in broadcast predicates."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
BASE = ROOT / "tmp_v173_followup" / "task066.onnx"

model = onnx.load(BASE)
kept = [node for node in model.graph.node if node.output[0] != "m_s"]
for node in kept:
    node.input[:] = ["m_u" if name == "m_s" else name for name in node.input]
del model.graph.node[:]
model.graph.node.extend(kept)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
target = HERE / "task066_direct_turn_broadcast.onnx"
onnx.checker.check_model(model, full_check=True)
onnx.save(model, target)
print(target)
