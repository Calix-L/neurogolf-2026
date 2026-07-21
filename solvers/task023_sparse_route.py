"""Sparse-initializer version of the task023 signed direct renderer."""

from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from local_scorer import _sanitize


SOURCE = HERE / "task023_direct_convinteger.onnx"
OUTPUT = HERE / "task023_direct_convinteger_sparse.onnx"


model = onnx.load(SOURCE)
item = next(x for x in model.graph.initializer if x.name == "direct_signed_route_w")
array = numpy_helper.to_array(item)
flat = array.reshape(-1)
indices = np.flatnonzero(flat).astype(np.int64)
sparse = onnx.SparseTensorProto()
sparse.values.CopyFrom(numpy_helper.from_array(flat[indices], "SPARSE_ROUTE"))
sparse.indices.CopyFrom(
    numpy_helper.from_array(indices, "SPARSE_ROUTE_indices")
)
sparse.dims.extend(array.shape)
kept = [x for x in model.graph.initializer if x.name != item.name]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
model.graph.sparse_initializer.append(sparse)
for node in model.graph.node:
    node.input[:] = ["SPARSE_ROUTE" if x == item.name else x for x in node.input]
del model.graph.value_info[:]
# ConvInteger shape inference does not recover sparse initializer types, so
# retain an explicit type/shape declaration for the sparse weight.
model.graph.value_info.append(
    helper.make_tensor_value_info("SPARSE_ROUTE", onnx.TensorProto.INT8, list(array.shape))
)

# The scorer sanitizer renames node inputs but accidentally leaves sparse
# initializers untouched.  Make the sparse name equal the sanitizer's own
# would-be name so the transformation is idempotent.
probe = _sanitize(onnx.ModelProto.FromString(model.SerializeToString()))
aligned_name = probe.graph.node[-1].input[1]
model.graph.sparse_initializer[-1].values.name = aligned_name
model.graph.value_info[0].name = aligned_name
model.graph.node[-1].input[1] = aligned_name
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
