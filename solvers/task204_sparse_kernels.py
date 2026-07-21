#!/usr/bin/env python3
"""Store task204's highly sparse QConv kernels as sparse initializers."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v150_task110" / "task204.onnx"
OUT = Path(__file__).with_name("task204_sparse_kernels.onnx")
NAMES = {"even_w", "odd_w", "even_fill_w", "odd_fill_w", "out_w"}

model = onnx.load(SRC)
dense = {x.name: x for x in model.graph.initializer if x.name in NAMES}
kept = [x for x in model.graph.initializer if x.name not in NAMES]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)

for name, tensor in dense.items():
    array = numpy_helper.to_array(tensor)
    flat = array.reshape(-1)
    index = np.flatnonzero(flat).astype(np.int64)
    values = numpy_helper.from_array(flat[index], name=name)
    indices = numpy_helper.from_array(index, name=name + "_indices")
    model.graph.sparse_initializer.append(
        onnx.helper.make_sparse_tensor(values, indices, list(array.shape))
    )
    model.graph.value_info.append(onnx.helper.make_tensor_value_info(
        name, tensor.data_type, list(array.shape)
    ))

onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
