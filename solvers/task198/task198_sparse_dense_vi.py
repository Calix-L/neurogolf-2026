#!/usr/bin/env python3
"""Try supplying dense shape metadata for a sparse rm32 initializer."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).with_name('task198_sparse_dense_vi.onnx')
m=onnx.load(ROOT/'tmp_v165_task191_saturated/task198.onnx')
rm=next(x for x in m.graph.initializer if x.name=='rm32');a=numpy_helper.to_array(rm)
coords=np.argwhere(a!=0).astype(np.int64);vals=a[tuple(coords.T)].astype(np.float32)
sp=helper.make_sparse_tensor(numpy_helper.from_array(vals,'rm32'),numpy_helper.from_array(coords,'rm32_indices'),list(a.shape))
kept=[x for x in m.graph.initializer if x.name!='rm32'];del m.graph.initializer[:];m.graph.initializer.extend(kept);m.graph.sparse_initializer.append(sp)
del m.graph.value_info[:];m.graph.value_info.append(helper.make_tensor_value_info('rm32',onnx.TensorProto.FLOAT,[3,7,30]))
m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
