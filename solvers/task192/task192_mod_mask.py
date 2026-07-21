#!/usr/bin/env python3
"""Exact compact task192 solver using 0/1/254 occupancy and bit validity."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
m = onnx.load(ROOT / "tmp_v119/task192.onnx")


def tensor(name, value):
    return numpy_helper.from_array(np.asarray(value), name=name)


# colored=0, real black=1, absent/padding=254.  BitwiseAnd(...,1) later maps
# real-background anchors to 1 and absent anchors back to zero.
w = np.full((1, 10, 1, 1), -254.0, dtype=np.float32)
w[:, 0] = -253.0
initializers = [
    tensor("w", w),
    tensor("b", np.asarray([254.0], dtype=np.float32)),
    tensor("zero_u8", np.asarray(0, dtype=np.uint8)),
    tensor("one_u8", np.asarray(1, dtype=np.uint8)),
    tensor("nonblack", np.asarray([0] + [1] * 9, dtype=np.float32).reshape(10, 1, 1)),
    tensor("colors", (np.arange(10, dtype=np.uint8) + 1).reshape(10, 1, 1)),
    tensor("pad30_compact", np.asarray([0, 0, 10, 10], dtype=np.int64)),
    tensor("ax23", np.asarray([2, 3], dtype=np.int64)),
]
del m.graph.initializer[:]
m.graph.initializer.extend(initializers)

conv = m.graph.node[0]
del conv.attribute[:]
conv.attribute.extend([
    helper.make_attribute("kernel_shape", [1, 1]),
    helper.make_attribute("pads", [0, 0, -10, -10]),
    helper.make_attribute("strides", [1, 1]),
])

nodes = [
    conv,
    m.graph.node[1],
    m.graph.node[2],
    m.graph.node[3],
    helper.make_node("Einsum", ["input", "nonblack"], ["cntm"],
                     equation="nchw,cij->ncij", name="cntm"),
    helper.make_node("ArgMax", ["cntm"], ["domi"], axis=1, keepdims=1,
                     name="domi"),
    helper.make_node("Cast", ["domi"], ["domu"], to=TensorProto.UINT8,
                     name="domu"),
    helper.make_node("Add", ["domu", "one_u8"], ["domcode"], name="domcode"),
    helper.make_node("BitwiseAnd", ["dilNP", "one_u8"], ["realu"],
                     name="realu"),
    helper.make_node("Where", ["erodeb", "domcode", "realu"], ["em"],
                     name="em"),
    helper.make_node("MaxPool", ["em"], ["idx20"], kernel_shape=[2, 2],
                     pads=[1, 1, 1, 1], strides=[1, 1], name="idx20"),
    helper.make_node("Pad", ["idx20", "pad30_compact", "zero_u8", "ax23"],
                     ["idx30"], mode="constant", name="idx30"),
    helper.make_node("Equal", ["idx30", "colors"], ["output"], name="output"),
]
del m.graph.node[:]
m.graph.node.extend(nodes)
del m.graph.value_info[:]

out = ROOT / "solvers_agent_task192_next/task192_bitmask.onnx"
onnx.checker.check_model(m, full_check=True)
onnx.save(m, out)
print(out)
