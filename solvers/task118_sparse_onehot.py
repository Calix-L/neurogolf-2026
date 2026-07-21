#!/usr/bin/env python3
"""Store task118's one-hot output color as a one-value sparse initializer."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v168_task148_concat_cast" / "task118.onnx"
OUT = Path(__file__).resolve().parent / "task118_sparse_onehot.onnx"

m = onnx.load(SRC); g = m.graph
x = next(t for t in g.initializer if t.name == "onehot8")
a = numpy_helper.to_array(x); nz = np.argwhere(a != 0)
sp = helper.make_sparse_tensor(
    numpy_helper.from_array(a[tuple(nz.T)], name="onehot8"),
    numpy_helper.from_array(nz.astype(np.int64), name="onehot8_indices"),
    list(a.shape),
)
kept = [t for t in g.initializer if t.name != "onehot8"]
del g.initializer[:]; g.initializer.extend(kept); g.sparse_initializer.append(sp)
del g.value_info[:]
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT); print(OUT)
