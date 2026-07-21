#!/usr/bin/env python3
"""Fuse task138's crop Pad into Conv using guaranteed out-of-grid sentinels."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
model = onnx.load(ROOT / "tmp_v89" / "task138.onnx")
graph = model.graph
del graph.value_info[:]

conv, cast, pad = graph.node[:3]
assert (conv.op_type, cast.op_type, pad.op_type) == ("Conv", "Cast", "Pad")
weight = next(value for value in graph.initializer if value.name == "collapseW26")
array = numpy_helper.to_array(weight).copy()
array[:, :, 0, 0] -= 10
index = list(graph.initializer).index(weight)
del graph.initializer[index]
graph.initializer.insert(index, numpy_helper.from_array(array.astype(np.float32), "collapseW26"))
graph.initializer.append(numpy_helper.from_array(np.array([10], np.float32), "crop_bias10"))
conv.input.append("crop_bias10")
conv.output[0] = "color_grid_f32_safe"
pads = next((attr for attr in conv.attribute if attr.name == "pads"), None)
if pads is None:
    conv.attribute.append(helper.make_attribute("pads", [0, 0, 2, 2]))
else:
    pads.ints[:] = [0, 0, 2, 2]
cast.input[0] = "color_grid_f32_safe"
cast.output[0] = "color_grid_pad"
graph.node.remove(pad)

# Generator maxima are H=26/W=25, hence row 26 and column 25 are guaranteed
# all-zero input padding and the biased Conv maps them to sentinel color 10.
for name, value in (("i32_thirty", 26), ("i32_col_pad", 25)):
    old = next(item for item in graph.initializer if item.name == name)
    idx = list(graph.initializer).index(old)
    del graph.initializer[idx]
    graph.initializer.insert(idx, numpy_helper.from_array(np.array([value], np.int32), name))

unused = next(value for value in graph.initializer if value.name == "pad_scalar_to_31")
graph.initializer.remove(unused)
onnx.checker.check_model(model, full_check=True)
target = Path(__file__).resolve().parent / "task138_fused_safe_sentinel.onnx"
onnx.save(model, target)
print(target)
