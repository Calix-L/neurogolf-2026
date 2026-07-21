#!/usr/bin/env python3
"""Replace dense repeated ArgMax corner selection with sparse NonZero."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
model = onnx.load(HERE / "task216_scalar_color.onnx")
g = model.graph

# Replace Flatten..Mod, retaining the first three image/corner-map nodes.
old = list(g.node[3:15])
for node in old:
    g.node.remove(node)

g.initializer.extend([
    numpy_helper.from_array(np.array(1, np.int64), "one_i64_nz"),
    numpy_helper.from_array(np.array(2, np.int64), "two_i64_nz"),
    numpy_helper.from_array(np.array(3, np.int64), "three_i64_nz"),
    numpy_helper.from_array(np.array(4, np.int64), "four_i64_nz"),
    numpy_helper.from_array(np.array([0, 0, 0], np.int64), "pad_prefix_nz"),
])
new = [
    helper.make_node("NonZero", ["cmap"], ["corner_nz"], name="sparse_corners"),
    helper.make_node("Shape", ["corner_nz"], ["corner_shape"], name="corner_shape"),
    helper.make_node("Gather", ["corner_shape", "one_i64_nz"], ["num_corners"],
                     axis=0, name="num_corners"),
    helper.make_node("Sub", ["four_i64_nz", "num_corners"], ["corner_pad"],
                     name="corner_pad"),
    helper.make_node("Unsqueeze", ["corner_pad"], ["corner_pad1"], axes=[0],
                     name="corner_pad1"),
    helper.make_node("Concat", ["pad_prefix_nz", "corner_pad1"], ["corner_pads"],
                     axis=0, name="corner_pads"),
    helper.make_node("Pad", ["corner_nz", "corner_pads"], ["corner_nz4"],
                     mode="edge", name="pad_corner_duplicate"),
    helper.make_node("Gather", ["corner_nz4", "two_i64_nz"], ["rows64"],
                     axis=0, name="corner_rows"),
    helper.make_node("Gather", ["corner_nz4", "three_i64_nz"], ["cols64"],
                     axis=0, name="corner_cols"),
    helper.make_node("Cast", ["rows64"], ["rows"], to=TensorProto.INT32,
                     name="rows_i32"),
    helper.make_node("Cast", ["cols64"], ["cols"], to=TensorProto.INT32,
                     name="cols_i32"),
]
for i, node in enumerate(new, 3):
    g.node.insert(i, node)

used = {x for n in g.node for x in n.input}
for value in list(g.initializer):
    if value.name not in used:
        g.initializer.remove(value)

onnx.checker.check_model(model, full_check=True)
target = HERE / "task216_nonzero_corners.onnx"
onnx.save(model, target)
print(target)
