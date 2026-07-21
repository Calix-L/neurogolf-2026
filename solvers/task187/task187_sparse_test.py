#!/usr/bin/env python3
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
src = ROOT / "solvers_agent_task187_fast" / "task187_serial_bytes.onnx"

for target_name in ("safe_name_17", "safe_name_0", "safe_name_11"):
    model = onnx.load(src)
    dense = next(item for item in model.graph.initializer if item.name == target_name)
    array = numpy_helper.to_array(dense)
    flat = array.reshape(-1)
    indices = np.flatnonzero(flat).astype(np.int64)
    values = flat[indices]
    sparse = onnx.SparseTensorProto()
    sparse.values.CopyFrom(numpy_helper.from_array(values, target_name))
    sparse.indices.CopyFrom(numpy_helper.from_array(indices, target_name + "_indices"))
    sparse.dims.extend(array.shape)
    kept = [item for item in model.graph.initializer if item.name != target_name]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    model.graph.sparse_initializer.extend([sparse])
    del model.graph.value_info[:]
    out = Path(__file__).resolve().parent / f"task187_sparse_{target_name}.onnx"
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, out)
