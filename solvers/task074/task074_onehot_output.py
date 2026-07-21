#!/usr/bin/env python3
"""Try replacing task074's channel comparison with a final OneHot."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
model = onnx.load(ROOT / "tmp_v87" / "task074.onnx")
graph = model.graph

# A rank-2 index tensor makes Gather([1,136], axis=1) return [1,30,30].
grid = next(value for value in graph.initializer if value.name == "cell_reps_grid")
array = numpy_helper.to_array(grid).reshape(30, 30)
graph.initializer.remove(grid)
graph.initializer.append(numpy_helper.from_array(array, "cell_reps_grid"))

chan = next(value for value in graph.initializer if value.name == "chan")
graph.initializer.remove(chan)
graph.initializer.extend([
    helper.make_tensor("depth", TensorProto.INT64, [], [10]),
    helper.make_tensor("values", TensorProto.UINT8, [2], [0, 1]),
])

equal = graph.node[-1]
assert equal.op_type == "Equal"
graph.node.remove(equal)
graph.node.append(helper.make_node(
    "OneHot", ["grid_flat", "depth", "values"], ["output"], axis=1, name="onehot"
))
graph.output[0].type.tensor_type.elem_type = TensorProto.UINT8
onnx.checker.check_model(model, full_check=True)
target = Path(__file__).resolve().parent / "task074_onehot.onnx"
onnx.save(model, target)
print(target)
