#!/usr/bin/env python3
"""Probe linear-index SparseTensorProto shape inference for exact task001 m."""
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
model = onnx.load(ROOT / "tmp_v221_pool/task001.onnx")
item = next(x for x in model.graph.initializer if x.name == "m")
array = numpy_helper.to_array(item)
flat_indices = np.flatnonzero(array.reshape(-1)).astype(np.int64)
values = array.reshape(-1)[flat_indices]
sparse = helper.make_sparse_tensor(
    numpy_helper.from_array(values, name="m"),
    numpy_helper.from_array(flat_indices, name="m_indices"),
    list(array.shape),
)
kept = [x for x in model.graph.initializer if x.name != "m"]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
model.graph.sparse_initializer.append(sparse)
del model.graph.value_info[:]
print("nonzero", values.size)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, HERE / "task001_sparse_linear_indices.onnx")
