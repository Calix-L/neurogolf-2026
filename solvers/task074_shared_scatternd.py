#!/usr/bin/env python3
"""Build task074 with one shared D4-orbit map for ScatterND and GatherND."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
source = onnx.load(ROOT / "tmp_v87" / "task074.onnx")
initializers = {value.name: numpy_helper.to_array(value) for value in source.graph.initializer}

# ScatterND consumes updates shaped [1,1,30,30]. Its index prefix therefore has
# exactly that shape; the final singleton is the one-dimensional index into the
# 136-element orbit table. GatherND with the same tensor reconstructs the grid.
orbit_indices = initializers["cell_reps_grid"].reshape(1, 1, 30, 30, 1)
assert np.array_equal(
    initializers["cell_reps"].reshape(30, 30),
    orbit_indices.reshape(30, 30),
), "v87 ScatterElements and Gather orbit maps unexpectedly differ"

nodes = [
    helper.make_node("Conv", ["input", "color_w"], ["color_f"],
                     kernel_shape=[1, 1], name="colors"),
    helper.make_node("Cast", ["color_f"], ["color_u8"],
                     to=TensorProto.UINT8, name="to_u8"),
    helper.make_node("ScatterND", ["base", "orbit_indices", "color_u8"],
                     ["orbit_colors"], reduction="max", name="orbit_max"),
    helper.make_node("GatherND", ["orbit_colors", "orbit_indices"],
                     ["grid_color"], name="orbit_expand"),
    helper.make_node("Equal", ["grid_color", "chan"], ["output"], name="one_hot"),
]
graph = helper.make_graph(
    nodes,
    "task074_shared_scatternd",
    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
    [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
    [
        numpy_helper.from_array(initializers["color_w"], "color_w"),
        numpy_helper.from_array(initializers["base"].reshape(136), "base"),
        numpy_helper.from_array(orbit_indices.astype(np.int64), "orbit_indices"),
        numpy_helper.from_array(initializers["chan"], "chan"),
    ],
)
model = helper.make_model(
    graph,
    opset_imports=[helper.make_opsetid("", 18)],
    ir_version=8,
    producer_name="task074_fast",
)
onnx.checker.check_model(model, full_check=True)
target = Path(__file__).resolve().parent / "task074_shared_scatternd.onnx"
onnx.save(model, target)
print(target)
