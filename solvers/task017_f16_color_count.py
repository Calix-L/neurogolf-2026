#!/usr/bin/env python3
"""Compare task017's FP16 color count directly, without scalar squeeze/cast."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task017_hist6_slice.onnx"
OUTPUT = HERE / "task017_hist6_slice_f16count.onnx"

model = onnx.load(SOURCE)
drop = {"color_count__precast", "color_count"}
nodes = [node for node in model.graph.node
         if not any(value in drop for value in node.output)]
for node in nodes:
    node.input[:] = ["color_count_1d_f16" if value == "color_count" else
                     "six_f16" if value == "six_i32" else value
                     for value in node.input]
inits = [init for init in model.graph.initializer if init.name != "six_i32"]
inits.append(numpy_helper.from_array(np.asarray(6, np.float16), "six_f16"))
del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.initializer[:]
model.graph.initializer.extend(inits)
del model.graph.value_info[:]
model.graph.name = "task017_hist6_slice_f16count"
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
