#!/usr/bin/env python3
"""Keep task092 TopK values in uint8 and remove one redundant cast."""

from pathlib import Path

import onnx
from onnx import TensorProto


HERE = Path(__file__).resolve().parent
model = onnx.load(HERE / "task092_horizontal_scatternd.onnx")
graph = model.graph
del graph.value_info[:]

for output in ("safe_name_49", "safe_name_71"):
    node = next(node for node in graph.node if output in node.output)
    attr = next(attr for attr in node.attribute if attr.name == "to")
    attr.i = TensorProto.UINT8

cast80 = next(node for node in graph.node if "safe_name_80" in node.output)
topk81 = next(node for node in graph.node if "safe_name_81" in node.output)
topk81.input[0] = "safe_name_79"
graph.node.remove(cast80)

cast84 = next(node for node in graph.node if "safe_name_84" in node.output)
for node in graph.node:
    for index, name in enumerate(node.input):
        if name == "safe_name_84":
            node.input[index] = "safe_name_81"
graph.node.remove(cast84)

onnx.checker.check_model(model, full_check=True)
target = HERE / "task092_topk_u8.onnx"
onnx.save(model, target)
print(target)
