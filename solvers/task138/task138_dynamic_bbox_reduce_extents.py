#!/usr/bin/env python3
"""Remove task138's two extent-count kernels from the dynamic-bbox solver."""

from pathlib import Path

import onnx


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task138_dynamic_bbox.onnx"
TARGET = HERE / "task138_dynamic_bbox_reduce_extents.onnx"

model = onnx.load(SOURCE)
graph = model.graph
row = next(node for node in graph.node if "row_scores" in node.output)
col = next(node for node in graph.node if "col_scores" in node.output)
for current, axes in ((row, [1, 3]), (col, [1, 2])):
    current.op_type = "ReduceSum"
    del current.input[:]
    current.input.extend(["input"])
    del current.attribute[:]
    current.attribute.extend(
        [onnx.helper.make_attribute("axes", axes), onnx.helper.make_attribute("keepdims", 1)]
    )

used = {name for node in graph.node for name in node.input if name}
kept = [item for item in graph.initializer if item.name in used]
del graph.initializer[:]
graph.initializer.extend(kept)
del graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, TARGET)
print(TARGET)
