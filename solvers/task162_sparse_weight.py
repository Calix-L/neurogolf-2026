#!/usr/bin/env python3
"""Store task162's 14/160-nonzero Conv kernel as a sparse initializer."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
model = onnx.load(ROOT / "tmp_v98" / "task162.onnx")
graph = model.graph

dense = next(item for item in graph.initializer if item.name == "W4")
weight = numpy_helper.to_array(dense)
flat = weight.reshape(-1)
indices = np.flatnonzero(flat).astype(np.int64)
values = flat[indices].astype(weight.dtype)

graph.initializer.remove(dense)
sparse = helper.make_sparse_tensor(
    numpy_helper.from_array(values, name="W4"),
    numpy_helper.from_array(indices, name="W4_indices"),
    list(weight.shape),
)
graph.sparse_initializer.append(sparse)

onnx.checker.check_model(model, full_check=True)
target = HERE / "task162_sparse_weight.onnx"
onnx.save(model, target)
print(target)
