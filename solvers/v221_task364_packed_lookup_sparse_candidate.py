"""Test sparse storage for task364's packed lookup and convolution weights."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task364_mod24_lookup.onnx"
OUTPUT = HERE / "task364_mod24_sparse.onnx"
SPARSE_NAMES = {"tabA", "tabB"}


def sparse_from_dense(tensor: onnx.TensorProto) -> onnx.SparseTensorProto:
    array = numpy_helper.to_array(tensor)
    indices = np.argwhere(array != 0).astype(np.int64)
    values = array[tuple(indices.T)]
    return helper.make_sparse_tensor(
        numpy_helper.from_array(values, tensor.name),
        numpy_helper.from_array(indices),
        list(array.shape),
    )


def build() -> Path:
    model = onnx.load(SOURCE)
    converted = [
        sparse_from_dense(tensor)
        for tensor in model.graph.initializer
        if tensor.name in SPARSE_NAMES
    ]
    kept = [tensor for tensor in model.graph.initializer if tensor.name not in SPARSE_NAMES]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    model.graph.sparse_initializer.extend(converted)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(build())
