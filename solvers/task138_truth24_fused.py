#!/usr/bin/env python3
"""Fuse a guaranteed sentinel border into the truth-complete 24x23 solver."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


HERE = Path(__file__).resolve().parent
model = onnx.load(HERE / "task138_truth24.onnx")
graph = model.graph
del graph.value_info[:]
conv, cast, pad = graph.node[:3]
weight = next(value for value in graph.initializer if value.name == "collapseW26")
array = numpy_helper.to_array(weight).copy()
array[:, :, 0, 0] -= 10
idx = list(graph.initializer).index(weight)
del graph.initializer[idx]
graph.initializer.insert(idx, numpy_helper.from_array(array.astype(np.float32), "collapseW26"))
graph.initializer.append(numpy_helper.from_array(np.array([10], np.float32), "crop_bias10"))
conv.input.append("crop_bias10")
conv.output[0] = "color_grid_f32_safe"
pads = next(attr for attr in conv.attribute if attr.name == "pads")
pads.ints[:] = [0, 0, 2, 2]
cast.input[0] = "color_grid_f32_safe"
cast.output[0] = "color_grid_pad"
graph.node.remove(pad)
for name, value in (("i32_thirty", 26), ("i32_col_pad", 25)):
    old = next(item for item in graph.initializer if item.name == name)
    idx = list(graph.initializer).index(old)
    del graph.initializer[idx]
    graph.initializer.insert(idx, numpy_helper.from_array(np.array([value], np.int32), name))
graph.initializer.remove(next(value for value in graph.initializer
                              if value.name == "pad_scalar_to_31"))
onnx.checker.check_model(model, full_check=True)
target = HERE / "task138_truth24_fused.onnx"
onnx.save(model, target)
print(target)
