#!/usr/bin/env python3
"""Replace task158's all-zero QConv with an exact any-background MaxPool."""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v181_pool" / "task158.onnx"
TARGET = Path(__file__).resolve().parent / "task158_anybg_maxpool.onnx"

model = onnx.load(SOURCE)
graph = model.graph
solid = next(node for node in graph.node if "nbfull" in node.output)
combine = next(node for node in graph.node if "kcand" in node.output)

solid.op_type = "MaxPool"
del solid.input[:]
solid.input.extend(["isbg"])
solid.output[0] = "anybg"
del solid.attribute[:]
solid.attribute.extend([helper.make_attribute("kernel_shape", [3, 3])])

combine.op_type = "Min"
del combine.input[:]
combine.input.extend(["keyany", "anybg"])
del combine.attribute[:]

for item in graph.value_info:
    if item.name == "nbfull":
        item.name = "anybg"

used = {name for node in graph.node for name in node.input if name}
kept = [item for item in graph.initializer if item.name in used]
del graph.initializer[:]
graph.initializer.extend(kept)

model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, TARGET)
print(TARGET)
