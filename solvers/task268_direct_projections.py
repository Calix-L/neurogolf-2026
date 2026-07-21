#!/usr/bin/env python3
"""Compute task268's background row/column sums without a 10x10 crop."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "tmp_v192_pool" / "task268.onnx"
TARGET = HERE / "task268_direct_projections.onnx"

model = onnx.load(SOURCE)
old = list(model.graph.node)

row_weight = np.zeros((1, 10, 1, 10), np.float32)
row_weight[0, 0, 0, :] = 1
col_weight = np.zeros((1, 10, 10, 1), np.float32)
col_weight[0, 0, :, 0] = 1

# Negative bottom/right pads retain only the real 10x10 domain while each
# kernel performs the desired horizontal or vertical sum of channel zero.
nodes = [
    helper.make_node(
        "Conv", ["input", "bg_row_w"], ["bgrowf"],
        kernel_shape=[1, 10], pads=[0, 0, -20, -20],
    ),
    deepcopy(old[2]),
    helper.make_node(
        "Conv", ["input", "bg_col_w"], ["bgcolf"],
        kernel_shape=[10, 1], pads=[0, 0, -20, -20],
    ),
    deepcopy(old[4]),
]
nodes.extend(deepcopy(node) for node in old[5:])

del model.graph.node[:]
model.graph.node.extend(nodes)
model.graph.initializer.extend([
    numpy_helper.from_array(row_weight, "bg_row_w"),
    numpy_helper.from_array(col_weight, "bg_col_w"),
])

used = {name for node in nodes for name in node.input if name}
kept = [deepcopy(x) for x in model.graph.initializer if x.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
HERE.mkdir(parents=True, exist_ok=True)
onnx.save(model, TARGET)
print(TARGET)
