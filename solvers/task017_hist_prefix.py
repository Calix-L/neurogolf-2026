#!/usr/bin/env python3
"""Keep the six histogram features used by task017's ambiguity classifier."""

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "task017_short_period_4_7_8_sub.onnx"
OUTPUT = (Path(sys.argv[2]) if len(sys.argv) > 2 else
          HERE / "task017_short_period_hist6.onnx")

model = onnx.load(SOURCE)
inits = []
for init in model.graph.initializer:
    if init.name == "compact_hist_w":
        array = numpy_helper.to_array(init)[:, :6, :]
        inits.append(numpy_helper.from_array(array, init.name))
    else:
        inits.append(init)
inits.append(numpy_helper.from_array(np.asarray([7], np.int64), "hist_color_end"))
del model.graph.initializer[:]
model.graph.initializer.extend(inits)

nodes = []
for node in model.graph.node:
    if node.output == ["color_counts_u8"]:
        node.input[2] = "hist_color_end"
    if node.output == ["max_color"]:
        continue
    node.input[:] = ["max_color_1d" if value == "max_color" else value
                     for value in node.input]
    nodes.append(node)
del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.value_info[:]
model.graph.name = "task017_short_period_hist6"
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
