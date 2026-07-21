#!/usr/bin/env python3
"""Probe Constant.sparse_value feeding task001 Einsum."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
model = onnx.load(ROOT / "tmp_v221_pool/task001.onnx")
item = next(x for x in model.graph.initializer if x.name == "m")
array = numpy_helper.to_array(item)
coords = np.argwhere(array != 0).astype(np.int64)
values = array[tuple(coords.T)]
sparse = helper.make_sparse_tensor(
    numpy_helper.from_array(values), numpy_helper.from_array(coords), list(array.shape)
)
kept = [x for x in model.graph.initializer if x.name != "m"]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
constant = helper.make_node("Constant", [], ["m"], sparse_value=sparse)
model.graph.node.insert(0, constant)
del model.graph.value_info[:]
print("nonzero", values.size)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, HERE / "task001_sparse_constant.onnx")
