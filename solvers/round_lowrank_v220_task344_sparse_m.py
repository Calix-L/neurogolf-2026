#!/usr/bin/env python3
"""Replace task344's numerically dense M with its 66 meaningful COO entries."""
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v220_pool/task344.onnx"
OUTPUT = Path(__file__).resolve().parent / "task344_sparse_m.onnx"

model = onnx.load(SOURCE)
item = next(x for x in model.graph.initializer if x.name == "M")
array = numpy_helper.to_array(item).copy()
array[np.abs(array) < 1e-10] = 0
coordinates = np.argwhere(array != 0).astype(np.int64)
values = array[tuple(coordinates.T)]
print("dense", array.size, "sparse", values.size)

sparse = helper.make_sparse_tensor(
    numpy_helper.from_array(values, name=item.name),
    numpy_helper.from_array(coordinates, name=f"{item.name}_indices"),
    list(array.shape),
)
kept = [x for x in model.graph.initializer if x.name != item.name]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
model.graph.sparse_initializer.append(sparse)

# Preserve the known full-rank declaration despite ONNX shape inference's sparse
# initializer handling. Runtime and the full checker validate the actual graph.
del model.graph.value_info[:]
model.graph.value_info.append(
    helper.make_tensor_value_info(item.name, onnx.TensorProto.FLOAT, list(array.shape))
)
onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
