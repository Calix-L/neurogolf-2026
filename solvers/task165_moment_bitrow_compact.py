#!/usr/bin/env python3
"""Remove the bit-row clamp/epsilon tensors using a one-ULP high log scale."""
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


HERE = Path(__file__).resolve().parent
SRC = HERE / "task165_moment_locator.onnx"
OUT = HERE / "task165_moment_bitrow_compact.onnx"
m = onnx.load(SRC)
g = m.graph

for init in g.initializer:
    if init.name == "inv_ln2_f32":
        v = np.nextafter(np.float32(1.0 / np.log(2.0)), np.float32(np.inf))
        init.CopyFrom(numpy_helper.from_array(np.asarray(v, np.float32), init.name))

rebuilt = []
for n in g.node:
    out = n.output[0] if n.output else ""
    if out in {"column_bits_safe_f32", "column_last_row_f32"}:
        continue
    if out == "column_log_f32":
        n.input[0] = "column_bits_f32"
    if out == "maxrow30":
        n.input[0] = "column_log2_f32"
    rebuilt.append(n)
del g.node[:]
g.node.extend(rebuilt)
used = {x for n in g.node for x in n.input}
for init in list(g.initializer):
    if init.name not in used:
        g.initializer.remove(init)
del g.value_info[:]
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
