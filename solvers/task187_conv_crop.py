#!/usr/bin/env python3
"""Test whether Conv negative end-padding can crop with a 1x1 color kernel."""

from pathlib import Path

import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
BASE = ROOT / "tmp_v168_task148_concat_cast" / "task187.onnx"

model = onnx.load(BASE)
kernel = next(item for item in model.graph.initializer if item.name == "safe_name_17")
array = numpy_helper.to_array(kernel)[:, :, :1, :1]
kernel.CopyFrom(numpy_helper.from_array(array, "safe_name_17"))
conv = next(node for node in model.graph.node if node.output[0] == "safe_name_118")
del conv.attribute[:]
conv.attribute.extend([
    helper.make_attribute("kernel_shape", [1, 1]),
    helper.make_attribute("pads", [0, 0, -5, -5]),
])
del model.graph.value_info[:]
target = HERE / "task187_conv1_negative_crop.onnx"
onnx.checker.check_model(model, full_check=True)
onnx.save(model, target)
print(target)
