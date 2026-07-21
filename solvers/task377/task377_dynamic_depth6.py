#!/usr/bin/env python3
"""Full task377 repair with compact dynamic transition extraction."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = Path(__file__).resolve().parent
model = onnx.load(HERE / "task377_scan29_depth6.onnx")
graph = model.graph


def replace(name, values):
    old = next(value for value in graph.initializer if value.name == name)
    old.CopyFrom(numpy_helper.from_array(np.asarray(values), name))


# NonZero returns transition columns in row-major (left-to-right) order.  Pad by
# five then Slice the first five so the renderer retains its fixed six colors
# while avoiding five full-length ScatterElements work tensors.
start = next(i for i, node in enumerate(graph.node)
             if node.output and node.output[0] == "work0")
end = next(i for i, node in enumerate(graph.node)
           if node.output and node.output[0] == "cvraw")
extract = [
    helper.make_node("Slice", ["dr8", "s0", "s1", "ax0"], ["c0"]),
    helper.make_node("Not", ["dsame"], ["dchange"]),
    helper.make_node("NonZero", ["dchange"], ["transition_indices_2d"]),
    helper.make_node("Squeeze", ["transition_indices_2d", "ax0"],
                     ["transition_indices"]),
    helper.make_node("Gather", ["dA", "transition_indices"],
                     ["transition_colors_dynamic"], axis=0),
    helper.make_node("Pad", ["transition_colors_dynamic", "transition_pad"],
                     ["transition_colors_padded"], mode="constant"),
    helper.make_node("Slice", ["transition_colors_padded", "s0", "s5", "ax0"],
                     ["transition_colors"]),
    helper.make_node("Concat", ["c0", "transition_colors"], ["cvraw"], axis=0),
]
nodes = list(graph.node[:start]) + extract + list(graph.node[end + 1:])

# Keep renderer coordinates in signed int8 rather than float16.  Signed values
# are required because mirror coordinates become negative outside the logical
# output square.
mul_index = next(i for i, node in enumerate(nodes)
                 if node.output and node.output[0] == "twoN2_h")
nodes[mul_index] = helper.make_node("Add", ["R8", "R8"], ["twoN2_u8"])
mirror = next(node for node in nodes if node.output and node.output[0] == "mirror")
mirror.input[0] = "twoN2_u8"
replace("iv9", np.arange(11, dtype=np.int8).reshape(1, 1, 11))
replace("dvch", np.arange(6, dtype=np.int8).reshape(1, 6, 1))
replace("ar5", np.arange(6, dtype=np.int8))
r8 = next(node for node in nodes if node.output and node.output[0] == "R8")
next(attribute for attribute in r8.attribute if attribute.name == "to").i = TensorProto.INT8

# Direct OneHot color routing replaces Reshape + Equal + Cast and removes the
# 1x10 color lookup initializer.
shot_start = next(i for i, node in enumerate(nodes)
                  if node.output and node.output[0] == "cv_col")
shot_end = next(i for i, node in enumerate(nodes)
                if node.output and node.output[0] == "Shot")
shot = [
    helper.make_node("Cast", ["colorvec"], ["color_indices"], to=TensorProto.INT64),
    helper.make_node("OneHot", ["color_indices", "depth10", "oh_half"],
                     ["Shot"], axis=-1),
]
nodes = nodes[:shot_start] + shot + nodes[shot_end + 1:]
del graph.node[:]
graph.node.extend(nodes)

remove = {"one1_u", "sh51", "cwu"}
kept = [value for value in graph.initializer if value.name not in remove]
del graph.initializer[:]
graph.initializer.extend(kept)
graph.initializer.extend([
    numpy_helper.from_array(np.array([0, 5], dtype=np.int64), "transition_pad"),
    numpy_helper.from_array(np.array([5], dtype=np.int64), "s5"),
    numpy_helper.from_array(np.array(10, dtype=np.int64), "depth10"),
    numpy_helper.from_array(np.array([0.0, 1.0], dtype=np.float16), "oh_half"),
])

del graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
target = HERE / "task377_scan29_depth6_dynamic.onnx"
onnx.save(model, target)
print(target)
