#!/usr/bin/env python3
"""Narrow task092 horizontal ScatterND indices from INT64 to INT32."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
BASE = ROOT / "tmp_v171_followup" / "task092.onnx"

model = onnx.load(BASE)
cast = next(node for node in model.graph.node if node.output[0] == "hrow64")
for attr in cast.attribute:
    if attr.name == "to":
        attr.i = onnx.TensorProto.INT32
cast.output[0] = "hrow32"
for node in model.graph.node:
    node.input[:] = ["hrow32" if name == "hrow64" else name for name in node.input]
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
target = HERE / "task092_hindices_i32.onnx"
onnx.checker.check_model(model, full_check=True)
onnx.save(model, target)
print(target)
