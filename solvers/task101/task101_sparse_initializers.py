#!/usr/bin/env python3
"""Store zero-heavy task101 constants as ONNX sparse initializers."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper, helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v282_exact_rolling" / "task101.onnx"
OUTPUT = Path(__file__).with_name("task101_sparse_initializers.onnx")


def main() -> None:
    model = onnx.load(SOURCE)
    dense = []
    sparse = []
    converted = []
    for item in model.graph.initializer:
        array = np.asarray(numpy_helper.to_array(item))
        flat = array.reshape(-1)
        nz = np.flatnonzero(flat != 0)
        # Sparse tensors with an empty values vector are rejected by the local
        # scorer, so represent an all-zero tensor with one explicit zero.
        if not len(nz):
            nz = np.asarray([0], dtype=np.int64)
        if len(nz) >= flat.size:
            dense.append(item)
            continue
        values = numpy_helper.from_array(flat[nz], item.name)
        indices = numpy_helper.from_array(
            np.asarray(nz, dtype=np.int64), item.name + "__sparse_indices"
        )
        sparse.append(helper.make_sparse_tensor(values, indices, list(array.shape)))
        converted.append((item.name, flat.size, len(nz)))

    del model.graph.initializer[:]
    model.graph.initializer.extend(dense)
    model.graph.sparse_initializer.extend(sparse)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)
    print("converted", converted)


if __name__ == "__main__":
    main()
