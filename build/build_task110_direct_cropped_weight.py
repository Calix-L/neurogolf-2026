#!/usr/bin/env python3
"""Crop task110 direct detector's zero Conv tail using negative padding."""

from pathlib import Path

import onnx
from onnx import numpy_helper


SOURCE = Path("solvers_agent_task110_direct_lastday/task110_direct_compact_pad.onnx")
OUTPUT = Path("candidate_task110_direct_cropped_weight.onnx")

model = onnx.load(SOURCE)
graph = model.graph
weight = next(x for x in graph.initializer if x.name == "strip_w")
array = numpy_helper.to_array(weight)[:, :, :, :1]
weight.CopyFrom(numpy_helper.from_array(array, "strip_w"))
conv = next(x for x in graph.node if x.output == ["strip_f"])
conv.attribute.extend([onnx.helper.make_attribute("pads", [0, 0, 0, -26])])
del graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
