#!/usr/bin/env python3
"""Fold task054's line-flag casts into the four-element enable tensors.

The duplicate-row/column repair needs UINT8 flags for QLinearMatMul.  Casting
the completed 4x30 boolean line masks materializes another 120 bytes per
orientation.  Instead, cast the 4x1 enable flags and let Where produce UINT8
line masks directly, matching the pre-direct-paint representation.
"""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task054_direct_lines_union_both.onnx"
TARGET = HERE / "task054_direct_lines_union_both_castfold.onnx"

model = onnx.load(SOURCE)
graph = model.graph

for orientation in ("h", "v"):
    line_name = f"vs_{orientation}_lines_u8"
    line = next(node for node in graph.node if line_name in node.output)
    line_index = list(graph.node).index(line)
    enabled_u8 = f"direct_{orientation}_enabled_u8"
    graph.node.insert(
        line_index,
        helper.make_node(
            "Cast", [f"vs_{orientation}_enabled"], [enabled_u8],
            to=TensorProto.UINT8,
        ),
    )
    line.op_type = "Where"
    del line.input[:]
    line.input.extend([f"vs_{orientation}_domain", enabled_u8, "safe_name_2"])
    del line.attribute[:]

# The line masks and their vertical transpose are now already UINT8.
replacements = {
    "direct_h_flags_u8": "vs_h_lines_u8",
    "direct_v_flags_u8": "safe_name_313",
}
for node in graph.node:
    node.input[:] = [replacements.get(name, name) for name in node.input]
for node in list(graph.node):
    if any(name in replacements for name in node.output):
        graph.node.remove(node)

del graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, TARGET)
print(TARGET)
