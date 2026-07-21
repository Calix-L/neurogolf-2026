#!/usr/bin/env python3
"""Narrow task029's bounded rectangle-discriminant arithmetic to FP16."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task029_variadic_sum.onnx"
OUTPUT = HERE / "task029_fp16_detector.onnx"

model = onnx.load(SOURCE)
nodes = []
renamed = {
    "cnt": "cnt_f16",
    "half_sqrow": "half_sqrow_f16",
    "half_sqcol": "half_sqcol_f16",
}
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    for index, name in enumerate(node.input):
        if name in renamed:
            node.input[index] = renamed[name]
    nodes.append(node)
    if output in renamed:
        nodes.append(
            onnx.helper.make_node(
                "Cast", [output], [renamed[output]], to=TensorProto.FLOAT16
            )
        )
del model.graph.node[:]
model.graph.node.extend(nodes)

initializers = []
for item in model.graph.initializer:
    if item.name in {"one_const", "eps_const"}:
        initializers.append(
            numpy_helper.from_array(
                numpy_helper.to_array(item).astype(np.float16), item.name
            )
        )
    else:
        initializers.append(item)
del model.graph.initializer[:]
model.graph.initializer.extend(initializers)

del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
