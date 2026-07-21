#!/usr/bin/env python3
"""Replace task222's 30x30 shift initializer by its 29 nonzero entries."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v199_pool" / "task222.onnx"
OUT = Path(__file__).resolve().parent / "task222_sparse_shift.onnx"


def main() -> None:
    model = onnx.load(SRC)
    dense = [tensor for tensor in model.graph.initializer if tensor.name != "SH"]
    del model.graph.initializer[:]
    model.graph.initializer.extend(dense)

    values = numpy_helper.from_array(np.ones(29, dtype=np.float32), name="SH")
    # Coordinate form is explicit and avoids relying on linear-index ordering.
    coords = np.asarray([[i, i - 1] for i in range(1, 30)], dtype=np.int64)
    indices = numpy_helper.from_array(coords, name="SH_indices")
    model.graph.sparse_initializer.append(
        helper.make_sparse_tensor(values, indices, [30, 30])
    )

    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
