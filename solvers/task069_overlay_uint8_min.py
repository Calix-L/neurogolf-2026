#!/usr/bin/env python3
"""Overlay UINT8 Min binarization on the task069 v177 public-resource graph."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v177_pool" / "task069.onnx"
OUTPUT = Path(__file__).resolve().parent / "task069_overlay_uint8_min.onnx"

model = onnx.load(SOURCE)
model.graph.initializer.append(
    numpy_helper.from_array(np.asarray(1, dtype=np.uint8), name="one_u8")
)

nodes = []
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    if output in {"F_bool", "Fo_b"}:
        continue
    if output == "F_u8":
        nodes.append(onnx.helper.make_node("Min", ["Kcol", "one_u8"], ["F_u8"]))
        continue
    if output == "Forigin":
        nodes.append(onnx.helper.make_node("Min", ["Corigin", "one_u8"], ["Forigin"]))
        continue
    nodes.append(node)

del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.value_info[:]

onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
