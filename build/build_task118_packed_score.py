#!/usr/bin/env python3
"""Pack task118 inner-arm score and outer endpoint count in one uint8 map."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


SRC = Path("tmp_v282_exact_rolling/task118.onnx")
OUT = Path("candidate_task118_packed_score.onnx")

m = onnx.load(SRC)
g = m.graph

# Lexicographic encoding: J*9 + E, where J uses units 1(center)/2(inner
# arms) and E uses units 2 for the four radius-3 endpoints.
k = np.zeros((1, 1, 7, 7), np.uint8)
k[0, 0, 3, 3] = 9
for d in (-2, -1, 1, 2):
    k[0, 0, 3, 3 + d] = 18
    k[0, 0, 3 + d, 3] = 18
for d in (-3, 3):
    k[0, 0, 3, 3 + d] = 2
    k[0, 0, 3 + d, 3] = 2

for init in g.initializer:
    if init.name == "scoreK2":
        init.CopyFrom(numpy_helper.from_array(k, "scoreK2"))
        break
g.initializer.append(numpy_helper.from_array(np.asarray(9, np.uint8), "packed_nine"))

nodes = []
for raw in g.node:
    out = raw.output[0] if raw.output else ""
    if out in {"s3", "m2", "m3", "useArm2", "score"}:
        if out == "m2":
            nodes.extend([
                helper.make_node("ReduceMax", ["s2"], ["packed_max"],
                                 name="packed_max", keepdims=0),
                helper.make_node("Mod", ["packed_max", "packed_nine"],
                                 ["packed_outer"], name="packed_outer"),
                helper.make_node("Equal", ["packed_outer", "qzp"],
                                 ["useArm2"], name="useArm2"),
            ])
        continue
    node = deepcopy(raw)
    for i, name in enumerate(node.input):
        if name == "score":
            node.input[i] = "s2"
    nodes.append(node)

del g.node[:]
g.node.extend(nodes)
used = {x for node in nodes for x in node.input}
kept = [x for x in g.initializer if x.name in used]
del g.initializer[:]
g.initializer.extend(kept)
del g.value_info[:]
m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
