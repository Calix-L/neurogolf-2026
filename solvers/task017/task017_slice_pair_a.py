#!/usr/bin/env python3
"""Replace task017's first-ten Gather and index vector by an attribute-equivalent Slice."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task017_hist6_robust.onnx"
OUTPUT = HERE / "task017_hist6_slice.onnx"

model = onnx.load(SOURCE)
kept = []
for init in model.graph.initializer:
    if init.name == "pair_left":
        continue
    if init.name == "trig_idx0":
        kept.append(numpy_helper.from_array(np.asarray([0], np.int64), "trig_idx0"))
    else:
        kept.append(init)
del model.graph.initializer[:]
model.graph.initializer.extend(kept)

nodes = []
for node in model.graph.node:
    if node.output == ["pair_a"]:
        nodes.append(helper.make_node(
            "Slice", ["phase_observed", "trig_idx0", "color_end", "squeeze_top"],
            ["pair_a"], name="pair_a"))
    else:
        nodes.append(node)
del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.value_info[:]
model.graph.name = "task017_hist6_slice"
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
