#!/usr/bin/env python3
"""Derive task145 row/column occupancy directly from its boolean core."""
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "task145_bool_inside.onnx"
m = onnx.load(ROOT / "tmp_v98/task145.onnx")
g = m.graph
g.initializer.extend([
    numpy_helper.from_array(np.array([3], np.int64), "axis_col"),
    numpy_helper.from_array(np.array([2], np.int64), "axis_row"),
])
nodes = []
for n in g.node:
    out = n.output[0] if n.output else ""
    if out == "row_inside_f":
        nodes.append(helper.make_node("ReduceMax", ["z_bool", "axis_col"], ["row_inside"], keepdims=1))
    elif out == "col_inside_f":
        nodes.append(helper.make_node("ReduceMax", ["z_bool", "axis_row"], ["col_inside"], keepdims=1))
    elif out in {"row_inside", "col_inside"}:
        continue
    else:
        nodes.append(n)
del g.node[:]
g.node.extend(nodes)
del g.value_info[:]
for opset in m.opset_import:
    if opset.domain in {"", "ai.onnx"}:
        opset.version = 20
used = {x for n in g.node for x in n.input}
keep = [x for x in g.initializer if x.name in used]
del g.initializer[:]
g.initializer.extend(keep)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
