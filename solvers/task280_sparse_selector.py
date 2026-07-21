#!/usr/bin/env python3
"""Store task280's 20x30 spatial selector as an exact sparse initializer."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v188_pool" / "task280.onnx"
OUTPUT = Path(__file__).resolve().parent / "task280_sparse_selector.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    dense = next(item for item in model.graph.initializer if item.name == "spatial_select")
    array = numpy_helper.to_array(dense)
    assert array.shape == (20, 30)
    rows, cols = np.nonzero(array)
    assert len(rows) == 20
    assert np.array_equal(rows, cols)
    assert np.array_equal(array[rows, cols], np.ones(20, dtype=np.float32))

    # local/Kaggle sanitizer currently skips sparse initializer names.  Dense
    # initializers consume t_0..t_20, so make this name the next sanitizer name
    # and use it directly in graph nodes.
    sparse_name = "t_21"
    values = numpy_helper.from_array(
        np.ones((20,), dtype=np.float32), sparse_name
    )
    indices = numpy_helper.from_array(
        np.stack([rows, cols], axis=1).astype(np.int64),
        "spatial_select_indices",
    )
    sparse = onnx.SparseTensorProto()
    sparse.values.CopyFrom(values)
    sparse.indices.CopyFrom(indices)
    sparse.dims.extend([20, 30])

    kept = [item for item in model.graph.initializer if item.name != "spatial_select"]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    model.graph.sparse_initializer.extend([sparse])
    for node in model.graph.node:
        node.input[:] = [sparse_name if name == "spatial_select" else name for name in node.input]
    # A sparse initializer is semantically a dense tensor input to graph ops;
    # adding ordinary tensor value_info conflicts with the checker sparse type.
    del model.graph.value_info[:]
    model.graph.value_info.extend([
        helper.make_sparse_tensor_value_info(sparse_name, TensorProto.FLOAT, [20, 30])
    ])
    onnx.checker.check_model(model)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
