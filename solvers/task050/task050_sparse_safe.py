#!/usr/bin/env python3
"""Generator-complete task050 with sparse kernel/palette initializers."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task050_fast" / "task050_zealous_radius14.onnx"
HERE = Path(__file__).resolve().parent
TARGET = HERE / "task050_sparse_safe.onnx"

m = onnx.load(SOURCE)
g = m.graph


def sparsify(name: str) -> None:
    dense = next(x for x in g.initializer if x.name == name)
    a = numpy_helper.to_array(dense)
    flat = a.reshape(-1)
    idx = np.flatnonzero(flat).astype(np.int64)
    vals = flat[idx]
    values = numpy_helper.from_array(vals, name=name)
    indices = numpy_helper.from_array(idx, name=name + "__indices")
    sparse = helper.make_sparse_tensor(values, indices, list(a.shape))
    g.initializer.remove(dense)
    g.sparse_initializer.append(sparse)


for tensor_name in ("wh", "wv"):
    sparsify(tensor_name)

onnx.checker.check_model(m, full_check=True)
onnx.save(m, TARGET)
print(TARGET)
