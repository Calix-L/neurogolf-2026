#!/usr/bin/env python3
"""Crop task110's latent label canvas to the real 29x29 task domain."""
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "task110_crop29.onnx"
OUT.parent.mkdir(exist_ok=True)
m = onnx.load(ROOT / "tmp_v98/task110.onnx")
g = m.graph
init = {x.name: x for x in g.initializer}

# A 2x2 kernel with only its top-left tap populated crops both spatial axes.
old = numpy_helper.to_array(init["w_label"])
w = np.zeros((1, 10, 2, 2), np.float32)
w[:, :, 0, 0] = old[:, :, 0, 0]
init["w_label"].CopyFrom(numpy_helper.from_array(w, "w_label"))

# Vertical period checks do not constrain the synthetic row 29: scmp=10 made
# that row vacuous.  Use the 29 real rows directly.
for p in (5, 6, 7, 8):
    name = f"ri30_{p}"
    a = numpy_helper.to_array(init[name])[:29].copy()
    init[name].CopyFrom(numpy_helper.from_array(a, name))

g.initializer.extend([
    numpy_helper.from_array(np.array([0, 1], np.int64), "pad_right_1"),
    numpy_helper.from_array(np.array([3], np.int64), "axis3"),
])

nodes = []
for n in g.node:
    # All pools saw a final all-zero row/column in the old 30x30 latent canvas.
    # MaxPool's uint8 padding is also zero, so extending the trailing pads is
    # exactly equivalent while retaining the old output height/width.
    if n.op_type == "MaxPool" and n.input[0] in {"strip", "labels"}:
        for a in n.attribute:
            if a.name == "pads":
                pads = list(a.ints)
                if n.input[0] == "strip":
                    pads[2] += 1
                elif n.output[0] in {"vt7", "vt9"}:
                    pads[2] += 1
                else:
                    pads[2] += 1
                    pads[3] += 1
                del a.ints[:]
                a.ints.extend(pads)
    if n.output and n.output[0] == "rstrip":
        n.output[0] = "rstrip29"
        nodes.append(n)
        nodes.append(helper.make_node("Pad", ["rstrip29", "pad_right_1", "zero", "axis3"], ["rstrip"]))
        continue
    if n.output and n.output[0] == "vtc":
        # svt is already width 29 after the crop, so this Slice is an identity.
        continue
    if "vtc" in n.input:
        n.input[:] = ["svt" if x == "vtc" else x for x in n.input]
    nodes.append(n)

del g.node[:]
g.node.extend(nodes)
del g.value_info[:]
used = {x for n in g.node for x in n.input}
keep = [x for x in g.initializer if x.name in used]
del g.initializer[:]
g.initializer.extend(keep)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
