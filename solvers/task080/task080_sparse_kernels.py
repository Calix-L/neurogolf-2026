#!/usr/bin/env python3
"""Store task080's two four-tap QLinearConv kernels sparsely."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task080_fp16_coords.onnx"
OUTPUT = HERE / "task080_sparse_kernels.onnx"
NAMES = {"safe_name_11", "safe_name_17"}

model = onnx.load(SOURCE)
selected = {item.name: item for item in model.graph.initializer if item.name in NAMES}
kept = [item for item in model.graph.initializer if item.name not in NAMES]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)

for name, tensor in selected.items():
    array = numpy_helper.to_array(tensor)
    indices = np.flatnonzero(array.reshape(-1)).astype(np.int64)
    values = array.reshape(-1)[indices]
    model.graph.sparse_initializer.append(
        onnx.helper.make_sparse_tensor(
            numpy_helper.from_array(values, name=name),
            numpy_helper.from_array(indices, name=name + "_indices"),
            list(array.shape),
        )
    )
    model.graph.value_info.append(
        onnx.helper.make_tensor_value_info(name, tensor.data_type, list(array.shape))
    )

onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
