#!/usr/bin/env python3
from pathlib import Path
import numpy as np,onnx
from onnx import numpy_helper
ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent/'task233_sparse_weights.onnx'
m=onnx.load(ROOT/'tmp_v92/task233.onnx')
for name in ('row_w','col_w'):
 a=onnx.numpy_helper.to_array(next(x for x in m.graph.initializer if x.name==name));idx=np.argwhere(a!=0).astype(np.int64);vals=a[tuple(idx.T)]
 sp=onnx.SparseTensorProto();sp.values.CopyFrom(numpy_helper.from_array(vals,name));sp.indices.CopyFrom(numpy_helper.from_array(idx));sp.dims.extend(a.shape);m.graph.sparse_initializer.append(sp)
keep=[x for x in m.graph.initializer if x.name not in {'row_w','col_w'}];del m.graph.initializer[:];m.graph.initializer.extend(keep)
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
