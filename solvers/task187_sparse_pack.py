#!/usr/bin/env python3
"""Try sparse initializers for the zero-heavy separable input pack."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
BASE = ROOT / "tmp_v168_task148_concat_cast" / "task187.onnx"


def sparse_tensor(item):
    array = numpy_helper.to_array(item)
    flat = array.reshape(-1)
    indices = np.flatnonzero(flat).astype(np.int64)
    sparse = onnx.SparseTensorProto()
    sparse.values.CopyFrom(numpy_helper.from_array(flat[indices], item.name))
    sparse.indices.CopyFrom(
        numpy_helper.from_array(indices, item.name + "_indices")
    )
    sparse.dims.extend(array.shape)
    return sparse


for names, tag in [
    (("pack_nonzero",), "nonzero"),
    (("pack_low_weights",), "low"),
    (("pack_high_weights",), "high"),
    (("pack_low_weights", "pack_high_weights"), "weights"),
    (("pack_nonzero", "pack_low_weights", "pack_high_weights"), "all"),
]:
    model = onnx.load(BASE)
    chosen = [item for item in model.graph.initializer if item.name in names]
    kept = [item for item in model.graph.initializer if item.name not in names]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    model.graph.sparse_initializer.extend(sparse_tensor(item) for item in chosen)
    del model.graph.value_info[:]
    target = HERE / f"task187_sparse_pack_{tag}.onnx"
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, target)
    print(target)
