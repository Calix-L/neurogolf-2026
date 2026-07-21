#!/usr/bin/env python3
"""Encode actual cells negatively and padding positively to fuse the valid mask."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
m = onnx.load(ROOT / "tmp_v119/task192.onnx")


def replace_init(name, array):
    old = next(x for x in m.graph.initializer if x.name == name)
    old.CopyFrom(numpy_helper.from_array(np.asarray(array), name=name))


# Sparse 1x1 Conv plus negative end-padding gives the same top-left 20x20 crop.
# Codes are colored=-2, black=-1, absent/padding=127.
w = np.full((1, 10, 1, 1), -129.0, dtype=np.float32)
w[:, 0] = -128.0
replace_init("w", w)
replace_init("b", np.asarray([127.0], dtype=np.float32))
replace_init("zero_u8", np.asarray(0, dtype=np.int8))
replace_init("c255", np.asarray(127, dtype=np.int8))
replace_init("colors", np.arange(10, dtype=np.int8).reshape(10, 1, 1))

# Remove the former `su == 2` constant and add the erosion target.
keep = [x for x in m.graph.initializer if x.name != "two_u8"]
del m.graph.initializer[:]
m.graph.initializer.extend(keep)
m.graph.initializer.extend([
    numpy_helper.from_array(np.asarray(-2, dtype=np.int8), name="neg2_i8")
])

conv = m.graph.node[0]
del conv.attribute[:]
conv.attribute.extend([
    helper.make_attribute("kernel_shape", [1, 1]),
    helper.make_attribute("pads", [0, 0, -10, -10]),
    helper.make_attribute("strides", [1, 1]),
])

m.graph.node[1].attribute[0].i = TensorProto.INT8
m.graph.node[3].input[1] = "neg2_i8"
m.graph.node[7].attribute[0].i = TensorProto.INT8

# Replace Equal(su,2)+Where with Max(coverd,su): negative actual-cell codes
# are neutral, while +127 absent cells become a non-color sentinel.
old = list(m.graph.node)
max_idx = helper.make_node("Max", ["coverd", "su"], ["idx2"], name="idx2")
new = old[:10] + [max_idx] + old[12:]
del m.graph.node[:]
m.graph.node.extend(new)
del m.graph.value_info[:]

out = ROOT / "solvers_agent_task192_next/task192_signed_sentinel.onnx"
onnx.checker.check_model(m, full_check=True)
onnx.save(m, out)
print(out)
