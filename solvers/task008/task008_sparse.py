#!/usr/bin/env python3
"""Losslessly sparsify task008 constants with standard ONNX sparse initializers."""
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v86/task008.onnx"
OUT = Path(__file__).resolve().parent / "task008_sparse_init.onnx"
NAMES = {"cfwd", "crev", "select_red", "select_cyan", "chans"}


def main():
    model = onnx.load(SRC)
    dense = []
    sparse = []
    for init in model.graph.initializer:
        if init.name not in NAMES:
            dense.append(init)
            continue
        arr = numpy_helper.to_array(init)
        flat = arr.reshape(-1)
        indices = np.flatnonzero(flat).astype(np.int64)
        values = flat[indices]
        value_proto = numpy_helper.from_array(values, init.name)
        index_proto = numpy_helper.from_array(indices)
        sparse.append(helper.make_sparse_tensor(value_proto, index_proto, list(arr.shape)))
    assert len(sparse) == len(NAMES)
    del model.graph.initializer[:]
    model.graph.initializer.extend(dense)
    model.graph.sparse_initializer.extend(sparse)
    # ONNX's generic sparse-initializer inference currently looks only at the
    # values tensor rank.  Supply the logical dense types/shapes explicitly.
    existing_vi = {value.name for value in model.graph.value_info}
    for item in sparse:
        name = item.values.name
        if name not in existing_vi:
            model.graph.value_info.append(
                helper.make_tensor_value_info(name, item.values.data_type, list(item.dims))
            )
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
