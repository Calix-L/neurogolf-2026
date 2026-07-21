#!/usr/bin/env python3
"""Reduce task074's all-zero ScatterElements base to one sparse value."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v87" / "task074.onnx"
TARGET = Path(__file__).resolve().parent / "task074_sparse_base.onnx"


model = onnx.load(SOURCE)
base = next(value for value in model.graph.initializer if value.name == "base")
model.graph.initializer.remove(base)
values = helper.make_tensor("base", TensorProto.UINT8, [1], [0])
indices = helper.make_tensor("base_indices", TensorProto.INT64, [1], [0])
model.graph.sparse_initializer.append(
    helper.make_sparse_tensor(values, indices, list(base.dims))
)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, TARGET)
print(TARGET)
