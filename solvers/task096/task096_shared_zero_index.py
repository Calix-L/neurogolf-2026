#!/usr/bin/env python3
"""Reuse the existing INT64 zero vector as the scalar ScatterElements index."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
BASE = ROOT / "tmp_v169_task255_shared" / "task096.onnx"

model = onnx.load(BASE)
for node in model.graph.node:
    node.input[:] = [
        "slice_start_0_i64" if name == "zero_index_vec_i32" else name
        for name in node.input
    ]
kept = [x for x in model.graph.initializer if x.name != "zero_index_vec_i32"]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
target = HERE / "task096_shared_zero_index.onnx"
onnx.checker.check_model(model, full_check=True)
onnx.save(model, target)
print(target)
