#!/usr/bin/env python3
"""Store the zero-heavy ScatterElements seed sparsely with explicit type info."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
BASE = ROOT / "tmp_v169_task255_shared" / "task096.onnx"

model = onnx.load(BASE)
name = "zero_color_by_radius_u8"
dense = next(x for x in model.graph.initializer if x.name == name)
array = numpy_helper.to_array(dense)
indices = np.flatnonzero(array).astype(np.int64)
sparse = onnx.SparseTensorProto()
sparse.values.CopyFrom(numpy_helper.from_array(array[indices], name))
sparse.indices.CopyFrom(numpy_helper.from_array(indices, name + "_indices"))
sparse.dims.extend(array.shape)

kept = [x for x in model.graph.initializer if x.name != name]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
model.graph.sparse_initializer.append(sparse)
model.graph.value_info.append(
    helper.make_tensor_value_info(name, onnx.TensorProto.UINT8, list(array.shape))
)
target = HERE / "task096_sparse_scatter_seed.onnx"
onnx.checker.check_model(model, full_check=True)
onnx.save(model, target)
print(target)
