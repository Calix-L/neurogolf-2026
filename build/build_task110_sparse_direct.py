#!/usr/bin/env python3
"""Compact task110 direct-period constants with sparse initializers."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


SOURCE = Path("solvers_agent_task110_direct_lastday/task110_direct_compact_pad.onnx")
OUTPUT = Path("candidate_task110_sparse_direct.onnx")


def sparse_from_dense(array: np.ndarray, name: str) -> onnx.SparseTensorProto:
    flat = array.reshape(-1)
    indices = np.flatnonzero(flat).astype(np.int64)
    values = flat[indices]
    sparse = onnx.SparseTensorProto()
    sparse.values.CopyFrom(numpy_helper.from_array(values, name))
    sparse.indices.CopyFrom(numpy_helper.from_array(indices, name + "_indices"))
    sparse.dims.extend(array.shape)
    return sparse


model = onnx.load(SOURCE)
graph = model.graph
arrays = {x.name: numpy_helper.to_array(x) for x in graph.initializer}

# The wide kernel only used its leftmost spatial tap.  Negative Conv padding
# keeps the exact 30x4 output while storing only ten channel coefficients.
conv = next(x for x in graph.node if x.output == ["strip_f"])
for attr in conv.attribute:
    if attr.name == "pads":
        del attr.ints[:]
        attr.ints.extend([0, 0, 0, -26])
        break
else:
    conv.attribute.extend([onnx.helper.make_attribute("pads", [0, 0, 0, -26])])
arrays["strip_w"] = arrays["strip_w"][:, :, :, :1]

sparse_names = {"strip_w", "palette_rows_concat"}
retained = [x for x in graph.initializer if x.name not in sparse_names]
del graph.initializer[:]
graph.initializer.extend(retained)
graph.sparse_initializer.extend(
    sparse_from_dense(arrays[name], name) for name in sorted(sparse_names)
)

del graph.value_info[:]
# Shape inference does not recover logical ranks from sparse initializers.
graph.value_info.extend(
    onnx.helper.make_sparse_tensor_value_info(
        name,
        onnx.helper.np_dtype_to_tensor_dtype(arrays[name].dtype),
        list(arrays[name].shape),
    )
    for name in sorted(sparse_names)
)
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
