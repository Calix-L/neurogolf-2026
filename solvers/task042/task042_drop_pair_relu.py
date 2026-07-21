#!/usr/bin/env python3
"""Probe whether task042's sparse pair shifter needs the intermediate ReLU."""

from copy import deepcopy
from pathlib import Path

import onnx


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "tmp_v192_pool" / "task042.onnx"
TARGET = HERE / "task042_drop_pair_relu.onnx"

model = onnx.load(SOURCE)
nodes = []
for node in model.graph.node:
    if node.output and node.output[0] == "m1_pair":
        continue
    copy = deepcopy(node)
    copy.input[:] = ["m1_pair_score" if name == "m1_pair" else name
                     for name in copy.input]
    nodes.append(copy)
del model.graph.node[:]
model.graph.node.extend(nodes)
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
