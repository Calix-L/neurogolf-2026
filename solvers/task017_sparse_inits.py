#!/usr/bin/env python3
"""Probe sparse storage for zero-heavy task017 initializers."""

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task017_short_period_1_2_6.onnx"


def sparse(array: np.ndarray, name: str):
    coords = np.argwhere(array != 0).astype(np.int64)
    if not len(coords):
        coords = np.zeros((1, array.ndim), np.int64)
        values = np.zeros((1,), array.dtype)
    else:
        values = array[tuple(coords.T)]
    return helper.make_sparse_tensor(
        numpy_helper.from_array(values, name),
        numpy_helper.from_array(coords, name + "_indices"),
        list(array.shape),
    )


names = set(sys.argv[1].split(","))
model = onnx.load(SOURCE)
kept = []
for init in model.graph.initializer:
    if init.name in names:
        array = numpy_helper.to_array(init)
        model.graph.sparse_initializer.append(sparse(array, init.name))
        model.graph.value_info.append(helper.make_tensor_value_info(
            init.name, init.data_type, list(init.dims)))
    else:
        kept.append(init)
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
model.graph.name = "task017_sparse_" + "_".join(sorted(names))
onnx.checker.check_model(model, full_check=True)
target = HERE / (model.graph.name + ".onnx")
onnx.save(model, target)
print(target)
