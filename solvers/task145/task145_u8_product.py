#!/usr/bin/env python3
"""Keep task145 rectangle width, height, and area in uint8."""

from pathlib import Path
import onnx

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "task145_u8_product.onnx"
model = onnx.load(ROOT / "tmp_v93" / "task145.onnx")

for node in model.graph.node:
    if node.output == ["neg_width"]:
        node.op_type = "Sub"
        node.input[:] = ["twenty_u8", "lr_sum_u8"]
        node.output[:] = ["width_u8"]
        del node.attribute[:]
    elif node.output == ["neg_height"]:
        node.op_type = "Sub"
        node.input[:] = ["twenty_u8", "ud_sum_u8"]
        node.output[:] = ["height_u8"]
        del node.attribute[:]
    elif node.output == ["area"]:
        node.input[:] = ["width_u8", "height_u8"]

used = {name for node in model.graph.node for name in node.input}
kept = [item for item in model.graph.initializer if item.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUT)
print(OUT)
