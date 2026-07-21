#!/usr/bin/env python3
"""Probe sparse storage for task279's five-tap QLinearConv kernel."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v172_shrink_conv_borders" / "task279.onnx"
OUTPUT = Path(__file__).resolve().parent / "task279_sparse_degree.onnx"

model = onnx.load(SOURCE)
kept = []
for tensor in model.graph.initializer:
    if tensor.name != "degree_k":
        kept.append(tensor)
        continue
    array = numpy_helper.to_array(tensor)
    indices = np.flatnonzero(array.reshape(-1)).astype(np.int64)
    values = array.reshape(-1)[indices]
    model.graph.sparse_initializer.append(
        helper.make_sparse_tensor(
            numpy_helper.from_array(values, name=tensor.name),
            numpy_helper.from_array(indices, name=tensor.name + "_indices"),
            list(array.shape),
        )
    )
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
