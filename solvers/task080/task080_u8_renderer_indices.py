#!/usr/bin/env python3
"""Use compact uint8 arithmetic for task080's 30-element renderer index map."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task080_dense_stride_packed_neighbors.onnx"
OUTPUT = HERE / "task080_packed_neighbors_u8_indices.onnx"

model = onnx.load(SOURCE)
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    if output in {"safe_name_40", "safe_name_80"}:
        next(a for a in node.attribute if a.name == "to").i = TensorProto.UINT8
    elif output == "stride_minus_one":
        node.op_type = "Cast"
        node.input[:] = ["safe_name_36"]
        del node.attribute[:]
        node.attribute.extend([onnx.helper.make_attribute("to", TensorProto.UINT8)])
    elif output == "safe_name_90":
        next(a for a in node.attribute if a.name == "to").i = TensorProto.INT32

replacements = {
    "safe_name_21": np.arange(30, dtype=np.uint8),
    "safe_name_24": np.asarray([10], dtype=np.uint8),
    "safe_name_25": np.asarray([11], dtype=np.uint8),
    "one_f16": np.asarray(1, dtype=np.uint8),
}
kept = []
for item in model.graph.initializer:
    if item.name in replacements:
        kept.append(numpy_helper.from_array(replacements[item.name], item.name))
    else:
        kept.append(item)
del model.graph.initializer[:]
model.graph.initializer.extend(kept)

del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
