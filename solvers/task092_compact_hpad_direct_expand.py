#!/usr/bin/env python3
"""Also let Expand prepend singleton dimensions to the vertical columns."""

from pathlib import Path

import onnx


HERE = Path(__file__).resolve().parent
BASE = HERE / "task092_compact_hindex_pad.onnx"

model = onnx.load(BASE)
kept = [node for node in model.graph.node if node.output[0] != "vcol4"]
for node in kept:
    node.input[:] = ["vcol32" if name == "vcol4" else name for name in node.input]
del model.graph.node[:]
model.graph.node.extend(kept)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
target = HERE / "task092_compact_hpad_direct_expand.onnx"
onnx.checker.check_model(model, full_check=True)
onnx.save(model, target)
print(target)
