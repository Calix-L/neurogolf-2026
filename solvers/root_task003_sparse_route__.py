"""Probe a sparse two-entry ConvInteger route for task003."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "task003.onnx"
model = onnx.load(ROOT / "tmp_v263_exact_rolling/task003.onnx")
graph = model.graph

dense = next(x for x in graph.initializer if x.name == "route")
graph.initializer.remove(dense)
values = numpy_helper.from_array(np.array([-1, 1], np.int8), "route")
indices = numpy_helper.from_array(
    np.array([[0, 0, 0, 0], [2, 0, 0, 0]], np.int64)
)
graph.sparse_initializer.append(
    onnx.helper.make_sparse_tensor(values, indices, [10, 1, 1, 1])
)

onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUT)
print(OUT)
