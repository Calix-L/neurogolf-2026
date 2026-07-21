#!/usr/bin/env python3
"""Shrink the color Conv to 1x1 and crop with negative end padding."""

from pathlib import Path

import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
BASE = ROOT / "tmp_v168_task148_concat_cast" / "task324.onnx"

model = onnx.load(BASE)
kernel = next(x for x in model.graph.initializer if x.name == "color_kernel")
array = numpy_helper.to_array(kernel)[:, :, :1, :1]
kernel.CopyFrom(numpy_helper.from_array(array, "color_kernel"))
conv = next(x for x in model.graph.node if x.output[0] == "color_f32")
del conv.attribute[:]
conv.attribute.extend([
    helper.make_attribute("kernel_shape", [1, 1]),
    helper.make_attribute("pads", [0, 0, -10, -10]),
])
del model.graph.value_info[:]
target = HERE / "task324_conv1_negative_crop.onnx"
onnx.checker.check_model(model, full_check=True)
onnx.save(model, target)
print(target)
