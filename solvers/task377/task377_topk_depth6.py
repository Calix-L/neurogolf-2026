#!/usr/bin/env python3
"""Compress task377's full scan/depth repair with one ordered TopK."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)
model = onnx.load(HERE / "task377_scan29_depth6.onnx")
graph = model.graph

# Replace five ArgMin/Gather/Scatter rounds with one ordered selection.  Each
# transition receives its unique column index (0..28), while non-transitions
# receive 255.  Smallest TopK therefore returns transition columns in left-to-
# right order.  Extra non-transitions, when nesting depth is below six, are
# already removed by the downstream valid-depth mask.
start = next(i for i, node in enumerate(graph.node)
             if node.output and node.output[0] == "work0")
end = next(i for i, node in enumerate(graph.node)
           if node.output and node.output[0] == "cvraw")
replacement = [
    helper.make_node("Slice", ["dr8", "s0", "s1", "ax0"], ["c0"]),
    helper.make_node("Where", ["dsame", "high_u8", "column_u8"],
                     ["transition_rank"]),
    helper.make_node("TopK", ["transition_rank", "top5"],
                     ["selected_rank", "transition_indices"], axis=0,
                     largest=0, sorted=1),
    helper.make_node("Gather", ["dA", "transition_indices"],
                     ["transition_colors"], axis=0),
    helper.make_node("Concat", ["c0", "transition_colors"], ["cvraw"], axis=0),
]
nodes = list(graph.node[:start]) + replacement + list(graph.node[end + 1:])

# Signed-byte renderer coordinates preserve negative mirror positions while
# halving the two coordinate vectors relative to float16.
mul_index = next(i for i, node in enumerate(nodes)
                 if node.output and node.output[0] == "twoN2_h")
nodes[mul_index] = helper.make_node("Add", ["R8", "R8"], ["twoN2_i8"])
next(node for node in nodes if node.output and node.output[0] == "mirror").input[0] = "twoN2_i8"
r8 = next(node for node in nodes if node.output and node.output[0] == "R8")
next(attribute for attribute in r8.attribute if attribute.name == "to").i = TensorProto.INT8

# OneHot replaces Reshape + Equal + Cast in the six-color routing path.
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

unused = {"one1_u", "sh51", "cwu"}
kept = [value for value in graph.initializer if value.name not in unused]
del graph.initializer[:]
graph.initializer.extend(kept)
graph.initializer.extend([
    numpy_helper.from_array(np.arange(29, dtype=np.float16), "column_u8"),
    numpy_helper.from_array(np.array(255, dtype=np.float16), "high_u8"),
    numpy_helper.from_array(np.array([5], dtype=np.int64), "top5"),
    numpy_helper.from_array(np.array(10, dtype=np.int64), "depth10"),
    numpy_helper.from_array(np.array([0.0, 1.0], dtype=np.float16), "oh_half"),
])

def replace(name, values):
    old = next(value for value in graph.initializer if value.name == name)
    old.CopyFrom(numpy_helper.from_array(np.asarray(values), name))

replace("ar5", np.arange(6, dtype=np.int8))
replace("iv9", np.arange(11, dtype=np.int8).reshape(1, 1, 11))
replace("dvch", np.arange(6, dtype=np.int8).reshape(1, 6, 1))

del graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
target = HERE / "task377_scan29_depth6_topk.onnx"
onnx.save(model, target)
print(target)
