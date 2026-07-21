#!/usr/bin/env python3
"""Probe sparse UINT8 QLinearConv kernels for task118."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT=Path(__file__).resolve().parents[1]
m=onnx.load(ROOT/'tmp_v168_task148_concat_cast/task118.onnx');g=m.graph
names={'scoreK2','scoreK3'}; chosen=[x for x in g.initializer if x.name in names]
kept=[x for x in g.initializer if x.name not in names];del g.initializer[:];g.initializer.extend(kept)
for x in chosen:
 a=numpy_helper.to_array(x);nz=np.argwhere(a!=0)
 g.sparse_initializer.append(helper.make_sparse_tensor(
  numpy_helper.from_array(a[tuple(nz.T)],name=x.name),numpy_helper.from_array(nz.astype(np.int64)),list(a.shape)))
onnx.checker.check_model(m,full_check=True)
out=Path(__file__).resolve().parent/'task118_sparse_kernels.onnx';onnx.save(m,out);print(out)
