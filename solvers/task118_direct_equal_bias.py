#!/usr/bin/env python3
"""Fuse task118's gray-and-covered test into one Equal.

The crop is encoded as 255 everywhere and 254 at red pixels.  A Conv bias also
makes the padded crop 255.  Separate signed negative stencils then recover the
original red-count scores, while the positive dynamic stencil still produces a
saturated 255 paint mask.  Equal(vc, pcount) consequently paints non-red cross
pixels without the charged Add tensor.
"""
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "task118_direct_equal_bias.onnx"

m = onnx.load(ROOT / "tmp_v98/task118.onnx")
g = m.graph
by_name = {x.name: x for x in g.initializer}

# Bias makes both real non-red pixels and the cropped padding exactly 255.
w1 = np.zeros((1, 10, 1, 1), np.float32)
w1[0, 2, 0, 0] = -1.0
by_name["W1"].CopyFrom(numpy_helper.from_array(w1, "W1"))
by_name["zp64"].CopyFrom(numpy_helper.from_array(np.array(255, np.uint8), "zp64"))
# A score-3 secondary peak can be induced by the arm of a true length-3 cross.
# The true center scores at least 4, so excluding that tie removes false paint
# now that the former packed-color fallback has been fused away.
by_name["c3"].CopyFrom(numpy_helper.from_array(np.array(4, np.uint8), "c3"))
by_name["c2"].CopyFrom(numpy_helper.from_array(np.array(3, np.uint8), "c2"))
nk3 = -numpy_helper.to_array(by_name["k3"]).astype(np.int8)
nk2 = -numpy_helper.to_array(by_name["k2"]).astype(np.int8)
# The painted cross center may itself be red.  Excluding that one location from
# center discovery breaks adjacent-center plateaus without changing the stencil
# later used to paint the selected cross.
nk3[0, 0, 3, 3] = 0
nk2[0, 0, 3, 3] = 0
g.initializer.extend([
    numpy_helper.from_array(np.array([255.0], np.float32), "bias255"),
    numpy_helper.from_array(nk3, "nk3"),
    numpy_helper.from_array(nk2, "nk2"),
    numpy_helper.from_array(np.array(0, np.int8), "zi"),
])

nodes = []
for n in g.node:
    if n.op_type == "Conv" and n.output[0] == "v":
        n.input.append("bias255")
    elif n.output[0] == "s3":
        n.input[3] = "nk3"
        n.input[5] = "zi"
    elif n.output[0] == "s2":
        n.input[3] = "nk2"
        n.input[5] = "zi"
    elif n.output[0] == "packed_target":
        continue
    elif n.output[0] == "S":
        n.input[:] = ["vc", "pcount"]
    nodes.append(n)
del g.node[:]
g.node.extend(nodes)
del g.value_info[:]

used = {name for n in g.node for name in n.input}
keep = [x for x in g.initializer if x.name in used]
del g.initializer[:]
g.initializer.extend(keep)

onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
