#!/usr/bin/env python3
"""Store task264's three 14x30 one-hot selectors as sparse initializers."""
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v212_pool" / "task264.onnx"
OUTPUT = Path(__file__).resolve().parent / "task264_sparse_selectors.onnx"

model = onnx.load(SOURCE)
targets = {"S0", "S1", "S2"}
kept = []
for initializer in model.graph.initializer:
    if initializer.name not in targets:
        kept.append(initializer)
        continue
    array = numpy_helper.to_array(initializer)
    coordinates = np.argwhere(array != 0).astype(np.int64)
    values = array[tuple(coordinates.T)]
    sparse = helper.make_sparse_tensor(
        numpy_helper.from_array(values, name=initializer.name),
        numpy_helper.from_array(coordinates, name=f"{initializer.name}_indices"),
        list(array.shape),
    )
    model.graph.sparse_initializer.append(sparse)

assert len(model.graph.sparse_initializer) == 3
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
# ONNX 1.20 shape inference currently reports sparse initializers as rank zero
# when inferring Einsum, even though the SparseTensorProto carries its full dims.
# Preserve the baseline value_info and let the full checker/runtime validate it.
onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
