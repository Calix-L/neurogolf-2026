#!/usr/bin/env python3
"""Store task015's 81-nonzero DST phase as a sparse initializer."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task015_cp_rank4_dense_v2.onnx"
OUTPUT = HERE / "task015_cp_rank4_sparse_phase.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    phase = next(init for init in model.graph.initializer if init.name == "phase")
    dense = numpy_helper.to_array(phase)
    coordinates = np.argwhere(dense != 0).astype(np.int64)
    values = dense[tuple(coordinates.T)].astype(np.float32)
    sparse = onnx.helper.make_sparse_tensor(
        numpy_helper.from_array(values, "phase"),
        numpy_helper.from_array(coordinates, "phase_indices"),
        list(dense.shape),
    )
    model.graph.initializer.remove(phase)
    model.graph.sparse_initializer.append(sparse)
    model.graph.value_info.append(
        helper.make_tensor_value_info("phase", TensorProto.FLOAT, list(dense.shape))
    )
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
