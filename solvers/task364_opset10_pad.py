#!/usr/bin/env python3
"""Use the opset-10 attribute form of Pad to remove six shape parameters."""

from pathlib import Path
import onnx
from onnx import helper

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "task364_opset10_pad.onnx"
model = onnx.load(ROOT / "tmp_v93" / "task364.onnx")

pad = next(node for node in model.graph.node if node.op_type == "Pad")
pad.input[:] = ["v1"]
del pad.attribute[:]
pad.attribute.extend([
    helper.make_attribute("mode", "constant"),
    helper.make_attribute("pads", [0, 0, 0, 0, 0, 0, 10, 8]),
    helper.make_attribute("value", 0.0),
])

remove = {"compact_pads_0", "pad_axes_2_3"}
kept = [item for item in model.graph.initializer if item.name not in remove]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
model.opset_import[0].version = 10
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUT)
print(OUT)
