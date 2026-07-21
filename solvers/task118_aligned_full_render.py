#!/usr/bin/env python3
"""Use the exact legal center origin and retain the full 28-column render."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
model = onnx.load(ROOT / "solvers_agent_task118_fast" / "task118_compact_baseline_repair.onnx")

for node in model.graph.node:
    if node.output and node.output[0] == "ch2":
        pads = next(attr for attr in node.attribute if attr.name == "pads")
        pads.ints[:] = [0, 0, -5, -2]
    elif node.output and node.output[0] in {"s2", "s3"}:
        # Width 23, but shift its represented centers from 1..23 to 2..24.
        pads = next(attr for attr in node.attribute if attr.name == "pads")
        pads.ints[:] = [1, 1, 1, 0]
    elif node.output and node.output[0] == "expanded":
        pads = next(attr for attr in node.attribute if attr.name == "pads")
        pads.ints[:] = [5, 5, 5, 6]

pads_hw = next(item for item in model.graph.initializer if item.name == "pads_hw")
index = list(model.graph.initializer).index(pads_hw)
model.graph.initializer.remove(pads_hw)
model.graph.initializer.insert(index, numpy_helper.from_array(
    np.array([0, 0, 5, 2], dtype=np.int64), "pads_hw"))

del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
target = HERE / "task118_aligned_full_render.onnx"
onnx.save(model, target)
print(target)
