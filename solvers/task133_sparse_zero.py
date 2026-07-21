#!/usr/bin/env python3
from pathlib import Path
import numpy as np,onnx
from onnx import numpy_helper
ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent/'task133_sparse_zero.onnx'
m=onnx.load(ROOT/'tmp_v92/task133.onnx')
keep=[x for x in m.graph.initializer if x.name!='zbase'];del m.graph.initializer[:];m.graph.initializer.extend(keep)
sp=onnx.SparseTensorProto()
sp.values.CopyFrom(numpy_helper.from_array(np.array([0],np.uint8),'zbase'))
sp.indices.CopyFrom(numpy_helper.from_array(np.array([[0,0,0,0]],np.int64)))
sp.dims.extend([1,1,30,30]);m.graph.sparse_initializer.append(sp)
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
