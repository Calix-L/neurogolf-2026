#!/usr/bin/env python3
"""Probe whether a sparse rm tensor can be shape-restored without scored storage."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).with_name('task198_sparse_reshape_probe.onnx')
m=onnx.load(ROOT/'tmp_v165_task191_saturated/task198.onnx')
rm=next(x for x in m.graph.initializer if x.name=='rm32')
a=numpy_helper.to_array(rm); coords=np.argwhere(a!=0).astype(np.int64); vals=a[tuple(coords.T)].astype(np.float32)
sp=helper.make_sparse_tensor(numpy_helper.from_array(vals,'rm_sparse'),numpy_helper.from_array(coords,'rm_sparse_idx'),list(a.shape))
kept=[x for x in m.graph.initializer if x.name!='rm32']; kept.append(numpy_helper.from_array(np.array([3,7,30],np.int64),'rm_shape'))
del m.graph.initializer[:];m.graph.initializer.extend(kept);m.graph.sparse_initializer.append(sp)
eins=next(n for n in m.graph.node if n.output[0]=='room_score'); eins.input[:]=['rm_dense' if x=='rm32' else x for x in eins.input]
m.graph.node.insert(list(m.graph.node).index(eins),helper.make_node('Reshape',['rm_sparse','rm_shape'],['rm_dense']))
del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
