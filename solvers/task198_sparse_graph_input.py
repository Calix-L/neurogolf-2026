#!/usr/bin/env python3
"""Probe a sparse rm32 initializer whose dense type/shape is declared as graph input."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
OUTDIR = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v319_safe080_table" / "task198.onnx"
OUTPUT = OUTDIR / "task198_sparse_graph_input.onnx"


def main() -> None:
    OUTDIR.mkdir(exist_ok=True)
    model = onnx.load(SOURCE)
    dense = next(x for x in model.graph.initializer if x.name == "rm32")
    array = numpy_helper.to_array(dense)
    coords = np.argwhere(array != 0).astype(np.int64)
    values = array[tuple(coords.T)].astype(np.float32)
    sparse = helper.make_sparse_tensor(
        numpy_helper.from_array(values, "rm32"),
        numpy_helper.from_array(coords, "rm32_indices"),
        list(array.shape),
    )
    model.graph.initializer.remove(dense)
    model.graph.sparse_initializer.append(sparse)
    model.graph.input.append(helper.make_tensor_value_info("rm32", TensorProto.FLOAT, list(array.shape)))
    del model.graph.value_info[:]
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(inferred, full_check=True)
    onnx.save(inferred, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
